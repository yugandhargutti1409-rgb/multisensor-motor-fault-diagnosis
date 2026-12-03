from http.server import BaseHTTPRequestHandler
from runtime import send, catalog


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        send(self, 200, {"status": "ready", "service": "motor-fault-workspace", "examples": len(catalog()["samples"])})
