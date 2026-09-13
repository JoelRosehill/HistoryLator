"""A small web server for doing the work, on the machine the book lives on.

Python's standard library only. No framework, no build step, no node_modules,
no database. A family member should be able to run one command years from now
and have it still work, and every dependency added is a way that stops being
true.

Bound to localhost by default. `--host 0.0.0.0` makes it reachable from the
rest of the network and prints what that means: this server has no login, and
the machine it runs on holds the photographs and an API key.
"""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import re
import socket
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import pageview, projects
from .config import PROJECT_ROOT
from .jobs import runner

log = logging.getLogger(__name__)

WEB_DIR = PROJECT_ROOT / "web"

#: Uploads are photographs of book pages. A 100 MP raw frame is about 30 MB;
#: anything far past that is not a page and should be refused before it is
#: written to disk rather than after.
MAX_UPLOAD = 80 * 1024 * 1024
MAX_BODY = 8 * 1024 * 1024

PAGE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _thumbnail(project: projects.Project, page: str, width: int = 240) -> bytes | None:
    """A small JPEG of the page, cached beside the data.

    The page list shows every page in the book. Sending 250 full-resolution
    photographs to a browser is the difference between a list that opens
    instantly on any laptop and one that locks up a good desktop, so the list
    never sees a full image.
    """
    import cv2

    cache = project.thumbs / f"{page}.jpg"
    source = project.stage("restored") / f"{page}.png"
    if not source.exists():
        raw = project.raw_image(page)
        if raw is None:
            return None
        source = raw

    if cache.exists() and cache.stat().st_mtime >= source.stat().st_mtime:
        return cache.read_bytes()

    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height = max(1, int(image.shape[0] * width / max(image.shape[1], 1)))
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        return None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(buf.tobytes())
    return buf.tobytes()


def _line_crop(project: projects.Project, page: str, index: int) -> bytes | None:
    """One line of handwriting, exactly as the recognition engines saw it.

    Read from the file the layout stage wrote rather than cut again here. The
    crop is not a rectangle: it follows the writing and is bounded halfway to
    the lines either side, so cutting a box from the page would show the
    reviewer something different from what was actually read, and the two would
    disagree about which words are even on the line.
    """
    written = project.stage("layout") / page / f"line_{index:03d}.png"
    if written.exists():
        return written.read_bytes()

    # Nothing written yet. Fall back to the manifest's bounding box so a
    # part-scanned page still shows something.
    import cv2

    manifest = project.stage("layout") / page / "lines.json"
    source = project.stage("restored") / f"{page}.png"
    if not manifest.exists() or not source.exists():
        return None
    try:
        lines = json.loads(manifest.read_text(encoding="utf-8"))["lines"]
    except (json.JSONDecodeError, KeyError):
        return None

    box = next((ln["box"] for ln in lines if ln.get("index") == index), None)
    if not box:
        return None
    image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None

    x0, y0, x1, y1 = (int(v) for v in box)
    crop = image[max(y0, 0):y1, max(x0, 0):x1]
    if crop.size == 0:
        return None
    ok, buf = cv2.imencode(".png", crop)
    return buf.tobytes() if ok else None


class Handler(BaseHTTPRequestHandler):
    server_version = "HistoryLator"
    protocol_version = "HTTP/1.1"

    # --- plumbing ----------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, body: bytes, content_type: str,
              extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # No external requests at all: every asset is served from this process,
        # so nothing about the manuscript can leave by way of the page.
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; "
                         "style-src 'self' 'unsafe-inline'; script-src 'self'")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8",
                   {"Cache-Control": "no-store"})

    def _body(self, limit: int = MAX_BODY) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length > limit:
            raise ApiError(413, f"that is larger than the {limit // 1024 // 1024} MB limit")
        return self.rfile.read(length) if length else b""

    def _payload(self) -> dict:
        raw = self._body()
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ApiError(400, f"could not read that as JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ApiError(400, "expected a JSON object")
        return data

    def _project(self, slug: str) -> projects.Project:
        project = projects.load(slug)
        if project is None:
            raise ApiError(404, f"no book called {slug!r}")
        return project

    @staticmethod
    def _page(name: str) -> str:
        if not PAGE_RE.match(name):
            raise ApiError(400, "that is not a page name")
        return name

    # --- routing -----------------------------------------------------------

    def do_GET(self) -> None:
        self._route("GET")

    def do_HEAD(self) -> None:
        self._route("GET")

    def do_POST(self) -> None:
        self._route("POST")

    def do_PUT(self) -> None:
        self._route("PUT")

    def _route(self, method: str) -> None:
        parsed = urllib.parse.urlparse(self.path)
        parts = [urllib.parse.unquote(p) for p in parsed.path.strip("/").split("/") if p]
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if parts and parts[0] == "api":
                self._api(method, parts[1:], query)
            elif parts and parts[0] == "img":
                self._image(parts[1:])
            else:
                self._static(parsed.path)
        except ApiError as exc:
            self._json({"error": exc.message}, exc.status)
        except BrokenPipeError:
            pass  # the browser navigated away mid-response
        except Exception as exc:
            log.exception("request failed: %s", self.path)
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    # --- api ---------------------------------------------------------------

    def _api(self, method: str, parts: list[str], query: dict) -> None:
        if not parts:
            raise ApiError(404, "no such endpoint")

        if parts == ["projects"] and method == "GET":
            return self._json({"projects": [p.as_dict() for p in projects.listing()]})

        if parts == ["projects"] and method == "POST":
            data = self._payload()
            title = str(data.get("title", "")).strip()
            if not title:
                raise ApiError(400, "give the book a name")
            try:
                project = projects.create(title, str(data.get("profile", "lite")))
            except FileExistsError as exc:
                raise ApiError(409, str(exc)) from exc
            return self._json(project.as_dict(), 201)

        if parts[0] != "projects" or len(parts) < 2:
            raise ApiError(404, "no such endpoint")
        project = self._project(parts[1])
        rest = parts[2:]

        if not rest and method == "GET":
            return self._json(project.as_dict())

        if rest == ["pages"] and method == "GET":
            return self._json({
                "pages": [project.status(p).as_dict() for p in project.page_names()],
                "progress": project.progress(),
            })

        if rest == ["upload"] and method == "POST":
            return self._upload(project)

        if rest == ["scan"] and method == "POST":
            data = self._payload()
            pages = data.get("pages")
            try:
                job = runner.start_scan(
                    project,
                    [self._page(p) for p in pages] if isinstance(pages, list) else None,
                    bool(data.get("force")),
                )
            except RuntimeError as exc:
                raise ApiError(409, str(exc)) from exc
            return self._json(job.as_dict())

        if rest == ["job"] and method == "GET":
            return self._json({**runner.get(project.slug).as_dict(),
                               "progress": project.progress()})

        if rest == ["job", "cancel"] and method == "POST":
            return self._json({"cancelled": runner.cancel(project.slug)})

        if rest[:1] == ["pages"] and len(rest) >= 2:
            page = self._page(rest[1])
            if len(rest) == 2 and method == "GET":
                return self._json(pageview.load(project, page))
            if rest[2:] == ["edits"] and method in ("PUT", "POST"):
                status = pageview.save(project, page, self._payload())
                pageview.export_verified(project, page)
                return self._json({"saved": True, "status": status})

        raise ApiError(404, "no such endpoint")

    def _upload(self, project: projects.Project) -> None:
        """One photograph per request, sent as raw bytes.

        Deliberately not multipart. Parsing multipart by hand is a classic
        source of subtle bugs, and the browser can just as easily send the file
        as the body with its name in a header. It also means a 30 MB frame is
        streamed rather than assembled in memory twice.
        """
        name = self.headers.get("X-Filename", "")
        stem = Path(urllib.parse.unquote(name)).stem
        suffix = Path(urllib.parse.unquote(name)).suffix.lower()
        if not PAGE_RE.match(stem) or suffix not in projects.IMAGE_SUFFIXES:
            raise ApiError(400, f"{name!r} is not a usable page image name")

        data = self._body(MAX_UPLOAD)
        if not data:
            raise ApiError(400, "the upload was empty")

        target = project.stage("raw") / f"{stem}{suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self._json({"page": stem, "bytes": len(data)}, 201)

    # --- images ------------------------------------------------------------

    def _image(self, parts: list[str]) -> None:
        if len(parts) < 3:
            raise ApiError(404, "no such image")
        project = self._project(parts[0])
        page = self._page(parts[1])

        if parts[2] == "thumb.jpg":
            data = _thumbnail(project, page)
            return self._image_response(data, "image/jpeg")

        if parts[2] == "page.png":
            path = project.stage("restored") / f"{page}.png"
            if not path.exists():
                raw = project.raw_image(page)
                if raw is None:
                    raise ApiError(404, "no image for that page")
                return self._image_response(
                    raw.read_bytes(),
                    mimetypes.guess_type(raw.name)[0] or "image/jpeg")
            return self._image_response(path.read_bytes(), "image/png")

        if parts[2] == "line" and len(parts) > 3:
            try:
                index = int(Path(parts[3]).stem)
            except ValueError as exc:
                raise ApiError(400, "line must be a number") from exc
            return self._image_response(_line_crop(project, page, index), "image/png")

        raise ApiError(404, "no such image")

    def _image_response(self, data: bytes | None, content_type: str) -> None:
        if data is None:
            raise ApiError(404, "no such image")
        # Page images never change once restored, and a reviewer scrolls back
        # over the same lines all day.
        self._send(200, data, content_type, {"Cache-Control": "private, max-age=3600"})

    # --- static ------------------------------------------------------------

    def _static(self, path: str) -> None:
        if path == "/favicon.ico":
            path = "/favicon.svg"   # the browser asks for .ico whatever the page says
        name = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (WEB_DIR / name).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            raise ApiError(404, "not found")
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type.endswith(("javascript", "json")):
            content_type += "; charset=utf-8"
        self._send(200, target.read_bytes(), content_type,
                   {"Cache-Control": "no-cache"})


def local_addresses(port: int) -> list[str]:
    """Addresses this machine can be reached on, for the startup banner."""
    urls = [f"http://localhost:{port}"]
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("10.255.255.255", 1))  # no packet is sent
        urls.append(f"http://{probe.getsockname()[0]}:{port}")
        probe.close()
    except OSError:
        pass
    return urls


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    projects.PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        # The commonest way this fails is the friendliest to explain: it is
        # already running in another window.
        raise SystemExit(
            f"Could not start on port {port}: {exc.strerror or exc}.\n"
            f"It may already be running. Open http://localhost:{port} to check,\n"
            f"or start this one on another port:  make serve PORT={port + 1}"
        ) from exc
    httpd.daemon_threads = True

    print(f"HistoryLator is running.\n")
    for url in local_addresses(port) if host != "127.0.0.1" else [f"http://localhost:{port}"]:
        print(f"    {url}")
    print(f"\nBooks are in {projects.PROJECTS_DIR}")
    if host not in ("127.0.0.1", "localhost"):
        print(
            "\n  This is reachable from your network. There is no password on it.\n"
            "  Anyone who can reach this address can read and change the book.\n"
            "  Do not forward this port to the internet."
        )
    print("\nPress Ctrl-C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Everything typed was already saved.")
    finally:
        httpd.server_close()
