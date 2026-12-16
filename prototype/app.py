"""Local demo, no dependencies, no API key, no external network calls."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from pathlib import Path
import json
from rag import intake,retrieve

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        p=urlparse(self.path)
        args=parse_qs(p.query)
        try:
            if p.path=="/":
                self.send(200,Path(__file__).with_name("index.html").read_bytes(),"text/html; charset=utf-8"); return
            case=args.get("case",["A"])[0]
            if case not in ("A","B"): raise ValueError("Choose case A or B.")
            if p.path=="/api/intake":
                payload=intake(case)
            elif p.path=="/api/search":
                q=args.get("q",[""])[0][:250]
                payload={"hits":[{"id":d.id,"source":d.source,"date":d.date,"text":d.text,"score":round(s,3)} for d,s in retrieve(case,q)]}
            else: self.send(404,b"Not found","text/plain"); return
            self.send(200,json.dumps(payload).encode(),"application/json")
        except ValueError as e:
            self.send(400,json.dumps({"error":str(e)}).encode(),"application/json")
    def send(self,status,body,content_type):
        self.send_response(status); self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(body))); self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff"); self.end_headers(); self.wfile.write(body)
    def log_message(self,*args): pass

if __name__=="__main__":
    print("Intake Evidence Lab: http://127.0.0.1:8000 (synthetic records only)")
    ThreadingHTTPServer(("127.0.0.1",8000),Handler).serve_forever()
