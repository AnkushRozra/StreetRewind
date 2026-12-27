"""Static file server with HTTP Range support (needed for video seeking).

Usage:  python serve.py [port]      then open http://localhost:8000/viewer/
"""
import http.server
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PUBLIC = ("/viewer/", "/data/", "/exterior/", "/exterior_hd/")   # nothing else in the folder is served


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def allowed(self):
        """Local pages only (stops DNS rebinding), and only the folders the viewer needs."""
        host = re.sub(r":\d+$", "", self.headers.get("Host", "")).lower()
        rel = os.path.relpath(self.translate_path(self.path), ROOT).replace(os.sep, "/")
        return host in ("127.0.0.1", "localhost") and ("/" + rel + "/").startswith(PUBLIC)

    def send_head(self):
        if not self.allowed():
            self.send_error(403)
            return None
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        size = os.path.getsize(path)
        start = int(m.group(1)) if m and m.group(1) else 0
        end = int(m.group(2)) if m and m.group(2) else size - 1
        end = min(end, size - 1)
        if start > end:
            self.send_error(416)
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        try:
            while remaining > 0:
                chunk = source.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            pass
        finally:
            self._remaining = None

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Serving {ROOT} on http://localhost:{port}/viewer/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), RangeHandler).serve_forever()
