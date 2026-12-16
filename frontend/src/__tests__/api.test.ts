import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, waitForJob } from "../api";
import { errorBody, jsonResponse, mockFetch } from "../test/mockApi";

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("parses the backend's standard error body into an ApiError", async () => {
    mockFetch([(url) => (url.pathname === "/api/patients/ONC-0000/documents" ? { status: 404, body: errorBody("patient_not_found", "No patient ONC-0000.") } : undefined)]);
    const err = await api.documents("ONC-0000").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 404, code: "patient_not_found", message: "No patient ONC-0000.", requestId: "test-req" });
  });

  it("explains a proxy error without a JSON body", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>Bad Gateway</html>", { status: 502 })));
    const err = (await api.health().catch((e: unknown) => e)) as ApiError;
    expect(err.code).toBe("api_unavailable");
    expect(err.message).toMatch(/not answering/);
  });

  it("reports a network failure clearly", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const err = (await api.patients().catch((e: unknown) => e)) as ApiError;
    expect(err.code).toBe("network_error");
  });

  it("sends JSON bodies for searches and encodes path parameters", async () => {
    const fetchMock = mockFetch();
    await api.search("ONC-1002", "biomarker panel", "hybrid", 3);
    await api.intake("ONC 1/2", "bm25");
    const [searchUrl, searchInit] = fetchMock.mock.calls[0]!;
    expect(String(searchUrl)).toBe("/api/retrieval/search");
    expect(JSON.parse(String((searchInit as RequestInit).body))).toEqual({ patient_id: "ONC-1002", query: "biomarker panel", strategy: "hybrid", top_k: 3 });
    expect(String(fetchMock.mock.calls[1]![0])).toBe("/api/patients/ONC%201%2F2/intake?strategy=bm25");
  });

  it("polls a job until it finishes", async () => {
    let n = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        n += 1;
        return jsonResponse({ job_id: "a", status: n < 3 ? "running" : "completed", stage: "x", progress: n * 30, stages: [] });
      }),
    );
    const seen: string[] = [];
    const job = await waitForJob("a", (j) => seen.push(j.status), 1);
    expect(job.status).toBe("completed");
    expect(seen).toEqual(["running", "running", "completed"]);
  });
});
