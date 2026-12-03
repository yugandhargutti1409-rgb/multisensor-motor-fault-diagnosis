from http.server import BaseHTTPRequestHandler
import json
from runtime import diagnose, send, MAX_BODY, DataFormatError, InputContractError


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return send(self, 413, {"error": "Hosted uploads are limited to 2.9 MB. Use an example or the local app for larger recordings."})
            payload = json.loads(self.rfile.read(length))
            return send(self, 200, diagnose(payload))
        except (ValueError, TypeError, DataFormatError, InputContractError):
            return send(self, 400, {"error": "The input is invalid. Choose a bundled example or a supported Paderborn .mat file smaller than 2.9 MB."})
        except Exception:
            import traceback
            traceback.print_exc()
            return send(self, 500, {"error": "The model service could not assess this recording. Please try again."})
