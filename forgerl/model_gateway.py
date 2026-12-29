"""Narrow Anthropic-only relay for disposable comparison runners.

Run in a trusted gateway container, never inside an agent container. Keep the
upstream key here. No model payloads, credentials or upstream errors are logged.
This is a bounded pilot relay, not a general multi-tenant billing service.
"""
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading

ALLOWED = {"/v1/messages", "/v1/messages/count_tokens"}
MAX_BODY = 2_000_000
MAX_RESPONSE = 16_000_000

class Limits:
    def __init__(self, model, requests, tokens):
        self.model=model; self.remaining=requests; self.tokens=tokens
        self.lock=threading.Lock()
    def authorize(self, path, body):
        if path not in ALLOWED or not isinstance(body,dict) or body.get("model") != self.model:
            return False
        if any(k in body for k in ("mcp_servers","container","service_tier")): return False
        tools=body.get("tools",[])
        if not isinstance(tools,list) or any(not isinstance(t,dict) or t.get("type","custom")!="custom" for t in tools): return False
        if path=="/v1/messages":
            n=body.get("max_tokens")
            if type(n) is not int or not 1<=n<=self.tokens: return False
        with self.lock:
            if self.remaining<=0: return False
            self.remaining-=1
        return True

def handler_factory(limits, key):
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def log_message(self,*args): pass
        def response(self,status,message):
            body=json.dumps({"type":"error","error":{"type":"api_error","message":message}}).encode()
            self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body))); self.send_header("Connection","close")
            self.end_headers(); self.wfile.write(body); self.close_connection=True
        def do_GET(self):
            if self.path=="/health":
                self.send_response(200); self.send_header("Content-Length","0"); self.end_headers()
            else: self.response(404,"route not available")
        def do_POST(self):
            if self.path not in ALLOWED or self.headers.get("Transfer-Encoding"):
                self.response(403,"route or encoding not allowed"); return
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=MAX_BODY: raise ValueError()
                body=json.loads(self.rfile.read(length))
            except (ValueError,UnicodeError):
                self.response(400,"invalid bounded JSON payload"); return
            if not limits.authorize(self.path,body):
                self.response(403,"model, token or request limit"); return
            # No client-controlled host, credentials, redirects or arbitrary headers.
            headers={"Content-Type":"application/json","x-api-key":key,
                     "anthropic-version":self.headers.get("anthropic-version","2023-06-01")}
            if self.headers.get("anthropic-beta"): headers["anthropic-beta"]=self.headers["anthropic-beta"]
            upstream=http.client.HTTPSConnection("api.anthropic.com",443,timeout=120)
            started=False
            try:
                upstream.request("POST",self.path,body=json.dumps(body,separators=(",",":")).encode(),headers=headers)
                r=upstream.getresponse()
                if not 200<=r.status<300:
                    self.response(r.status,"upstream request failed"); return
                self.send_response(r.status)
                self.send_header("Content-Type",r.getheader("Content-Type","application/json"))
                self.send_header("Connection","close")
                self.end_headers(); started=True; self.close_connection=True
                total=0
                while True:
                    chunk=r.read1(65536)
                    if not chunk: break
                    total+=len(chunk)
                    if total>MAX_RESPONSE: break
                    self.wfile.write(chunk); self.wfile.flush()
            except (OSError,http.client.HTTPException):
                if not started:
                    try: self.response(502,"upstream transport failure")
                    except OSError: pass
            finally: upstream.close()
    return Handler

def main():
    key=os.environ["ANTHROPIC_API_KEY"]
    if not key: raise ValueError("missing gateway credential")
    limits=Limits(os.environ["FORGERL_MODEL"],int(os.environ["FORGERL_REQUEST_CAP"]),int(os.environ["FORGERL_OUTPUT_CAP"]))
    ThreadingHTTPServer(("0.0.0.0",8080),handler_factory(limits,key)).serve_forever()

if __name__=="__main__": main()
