"""Checks a running demo from the outside: what visitors need works, and the rest is refused.

    python demo/smoke.py https://example.onrender.com
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")
failures = 0


def call(path, body=None, token=None, method=None):
    headers = {"User-Agent": "demo-smoke-test"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            status, text, info = response.status, response.read().decode(), response.headers
    except urllib.error.HTTPError as error:
        status, text, info = error.code, error.read().decode(), error.headers
    try:
        return status, json.loads(text), info
    except ValueError:
        return status, text, info


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}{f' ({detail})' if detail != '' else ''}")


started = time.monotonic()
status, page, info = call("/")
check("the web app loads", status == 200 and '<div id="root"' in page, f"{time.monotonic() - started:.1f} s")
check("security headers are set", "default-src 'none'" in (info.get("Content-Security-Policy") or ""))
status, version, _ = call("/version.json")
check("the version names the model honestly", status == 200 and version["model"].startswith("none"), f"commit {version['commit']}")

status, health, _ = call("/api/health")
parts = health["components"]
check("health names what is running", status == 200 and parts["embedder"]["name"].startswith("hashing") and not parts["llm"]["configured"], parts["embedder"]["name"])
status, patients, _ = call("/api/patients")
check("fictional patients are listed", status == 200 and len(patients) == 6)

seen = set()
quoted = 0
for patient in patients:
    status, intake, _ = call(f"/api/patients/{patient['patient_id']}/intake")
    seen.update(field["status"] for field in intake["fields"])
    quoted += sum(bool(value["citations"]) for field in intake["fields"] for value in field["values"])
check("documented, missing and conflicting fields are shown", {"documented", "missing", "conflict"} <= {s.replace("conflicting", "conflict") for s in seen}, ", ".join(sorted(seen)))
check("values carry citations", quoted > 10, quoted)
one = patients[0]["patient_id"]
status, summary, _ = call(f"/api/patients/{one}/summary")
check("a summary is written without a model", status == 200 and "offline" in json.dumps(summary))
status, result, _ = call("/api/retrieval/compare", {"patient_id": one, "query": "tumor stage"})
check("retrieval strategies can be compared", status == 200 and len(result["results"]) == 4)
status, results, _ = call("/api/evaluation/results")
check("the published evaluation is shown", status == 200 and "metadata" in results)

for method, path in [
    ("POST", f"/api/patients/{one}/documents"),
    ("PUT", f"/api/patients/{one}/corrections/stage"),
    ("DELETE", f"/api/patients/{one}/corrections/stage"),
    ("POST", "/api/evaluation/run"),
    ("POST", "/api//evaluation/run"),
]:
    status, *_ = call(path, {"value": "x"} if method != "DELETE" else None, method=method)
    check(f"refused: {method} {path}", status in (403, 404, 405), status)

print(f"{failures} check(s) failed" if failures else "all checks passed")
sys.exit(1 if failures else 0)
