from http.server import BaseHTTPRequestHandler
from runtime import catalog, send


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        send(self, 200, catalog())
