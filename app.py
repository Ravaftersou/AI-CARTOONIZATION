"""Local web server for Toon Studio. Start with: python app.py"""

from __future__ import annotations

import base64
import binascii
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from main import process_image

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8000
MAX_BODY_BYTES = 16 * 1024 * 1024
PAGES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/about.html": "about.html",
    "/services.html": "services.html",
    "/contact.html": "contact.html",
}
STATIC_FILES = {"/styles.css": "styles.css", "/app.js": "app.js"}


class ToonHandler(BaseHTTPRequestHandler):
    server_version = "ToonStudio/2.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        # Avoid per-frame stdout stalls during live camera streaming.
        command = getattr(self, "command", None)
        path = getattr(self, "path", "")
        if command == "POST" and urlparse(path).path == "/api/filter" and len(args) >= 2 and str(args[1]) == "200":
            return
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def respond(self, status: int, body: bytes, content_type: str, head_only: bool = False) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def _serve_get(self, head_only: bool = False) -> None:
        path = urlparse(self.path).path
        filename = PAGES.get(path) or STATIC_FILES.get(path)
        if filename:
            if path in PAGES:
                target = ROOT / "templates" / filename
            else:
                target = ROOT / filename
            content_type = "text/css; charset=utf-8" if filename.endswith(".css") else (
                "application/javascript; charset=utf-8" if filename.endswith(".js") else "text/html; charset=utf-8"
            )
            try:
                self.respond(200, target.read_bytes(), content_type, head_only=head_only)
            except OSError:
                self.respond(500, b"A project file is missing.", "text/plain; charset=utf-8", head_only=head_only)
        elif path == "/favicon.ico":
            self.respond(204, b"", "image/x-icon", head_only=head_only)
        else:
            self.respond(404, b"Page not found", "text/plain; charset=utf-8", head_only=head_only)

    def do_GET(self) -> None:
        self._serve_get(head_only=False)

    def do_HEAD(self) -> None:
        self._serve_get(head_only=True)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/filter":
            self.respond(404, b"Not found", "text/plain; charset=utf-8")
            return
        try:
            raw_length = self.headers.get("Content-Length")
            if raw_length is None:
                self.respond(400, b"Image data was missing.", "text/plain; charset=utf-8")
                return
            try:
                length = int(raw_length)
            except ValueError:
                self.respond(400, b"Invalid request size.", "text/plain; charset=utf-8")
                return
            if length <= 0:
                self.respond(400, b"Image data was missing.", "text/plain; charset=utf-8")
                return
            if length > MAX_BODY_BYTES:
                self.respond(413, b"Please choose an image smaller than 10 MB.", "text/plain; charset=utf-8")
                return
            raw_body = self.rfile.read(length)
            if len(raw_body) != length:
                self.respond(400, b"Incomplete image upload.", "text/plain; charset=utf-8")
                return
            payload = json.loads(raw_body)
            if not isinstance(payload, dict):
                raise ValueError("Invalid request format.")
            data_url = payload.get("image", "")
            if not isinstance(data_url, str) or "," not in data_url:
                raise ValueError("Image data was missing.")
            encoded_data = data_url.split(",", 1)[1].strip()
            if not encoded_data:
                raise ValueError("Image data was missing.")
            image_bytes = base64.b64decode(encoded_data, validate=True)
            if len(image_bytes) > 10 * 1024 * 1024:
                self.respond(413, b"Please choose an image smaller than 10 MB.", "text/plain; charset=utf-8")
                return
            output_format = payload.get("format", "png")
            result = process_image(
                image_bytes,
                look=payload.get("look", "cartoon"),
                max_side=payload.get("max_side", 1400),
                output_format=output_format,
            )
            content_type = "image/jpeg" if output_format == "jpeg" else "image/png"
            self.respond(200, result, content_type)
        except (ValueError, TypeError, json.JSONDecodeError, binascii.Error) as exc:
            self.respond(400, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
        except Exception:
            self.respond(500, b"Image processing failed. Please try another image.", "text/plain; charset=utf-8")


def main() -> None:
    try:
        server = ThreadingHTTPServer((HOST, PORT), ToonHandler)
    except OSError as exc:
        print(f"Could not start Toon Studio on http://{HOST}:{PORT}: {exc}")
        raise SystemExit(1) from exc
    server.daemon_threads = True
    print(f"Toon Studio is ready at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Toon Studio…")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
