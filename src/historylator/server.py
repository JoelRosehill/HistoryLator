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
import ssl
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import pageview, projects
from .config import PROJECT_ROOT
from .pipeline import for_project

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


def _overlay(project: projects.Project, page: str) -> dict:
    """The line boxes, and which of them have been read.

    Sent as geometry rather than as a picture with the boxes drawn on. The
    browser can then paint the page in as lines are read without fetching an
    image again for every line, which on a wall of eighteen pages is the
    difference between a live view and a stuttering one.
    """
    manifest = project.stage("layout") / page / "lines.json"
    if not manifest.exists():
        return {"page": page, "width": 0, "height": 0, "lines": [], "read": []}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"page": page, "width": 0, "height": 0, "lines": [], "read": []}

    restored = project.stage("restored") / f"{page}.png"
    width = height = 0
    if restored.exists():
        import cv2

        image = cv2.imread(str(restored), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            height, width = image.shape[:2]

    # Live progress first: the cache on disk is only written when a whole
    # engine finishes, so a page being read right now has nothing in it yet.
    from .pipeline import read_so_far

    read = read_so_far(project, page)
    if not read:
        htr_dir = project.stage("htr") / page
        for engine_file in (sorted(htr_dir.glob("*.json")) if htr_dir.is_dir() else []):
            try:
                readings = json.loads(engine_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            read = sorted({int(k) for k, v in (readings.get("lines") or {}).items()
                           if str(v).strip()})
            break

    return {
        "page": page, "width": width, "height": height,
        "lines": [[int(v) for v in line["box"]] for line in data.get("lines", [])],
        "read": read,
    }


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
            pipeline = for_project(project)
            if isinstance(pages, list):
                for page in pages:
                    pipeline.submit(self._page(page), bool(data.get("force")))
                queued = len(pages)
            else:
                queued = pipeline.submit_all(bool(data.get("force")))
            return self._json({"queued": queued, **pipeline.snapshot()})

        if rest == ["queue"] and method == "GET":
            limit = int((query.get("limit") or ["18"])[0])
            return self._json(for_project(project).snapshot(max(1, min(limit, 48))))

        # Kept so the older Pages screen keeps working.
        if rest == ["job"] and method == "GET":
            snap = for_project(project).snapshot()
            running = snap["working"] > 0
            return self._json({
                "kind": "scan", "state": "running" if running else "done",
                "total": snap["total"], "done": snap["done"],
                "page": snap["showing"][0]["page"] if snap["showing"] else "",
                "step": snap["showing"][0]["label"] if snap["showing"] else "",
                "elapsed": 0, "remaining": 0, "messages": [],
                "errors": [r["error"] for r in snap["showing"] if r["error"]][:12],
                "progress": project.progress(),
            })

        if rest == ["job", "cancel"] and method == "POST":
            for_project(project).stop()
            return self._json({"cancelled": True})

        if rest[:1] == ["pages"] and len(rest) >= 2:
            page = self._page(rest[1])
            if len(rest) == 2 and method == "GET":
                return self._json(pageview.load(project, page))
            if rest[2:] == ["overlay"] and method == "GET":
                return self._json(_overlay(project, page))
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

        # Straight into the pipeline. A photograph taken on a phone should be
        # being cleaned before the next one is taken, not waiting for somebody
        # to come back to a desk and press a button.
        for_project(project).submit(stem)
        self._json({"page": stem, "bytes": len(data), "queued": True}, 201)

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
        # Friendly addresses for the two pages a person types by hand.
        if path in ("/scan", "/scan/"):
            path = "/scan.html"
        elif path in ("/wall", "/wall/"):
            path = "/index.html"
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


def certificate_covers(certificate: Path, addresses: list[str]) -> bool:
    """Whether this certificate still names the addresses the machine has.

    Home networks hand out addresses by lease, so the one this machine had when
    the certificate was made may not be the one it has today. A certificate
    that does not name the current address still works, because it is
    self-signed and the phone has to be told to continue anyway, but the
    warning it shows is worse and easy to mistake for something being wrong.
    """
    try:
        from cryptography import x509

        names = x509.load_pem_x509_certificate(certificate.read_bytes()).extensions \
            .get_extension_for_class(x509.SubjectAlternativeName).value
        listed = {str(n.value) for n in names}
        return all(address in listed for address in addresses)
    except BaseException as exc:      # see _write_certificate
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise

    try:
        text = subprocess.run(
            ["openssl", "x509", "-in", str(certificate), "-noout", "-text"],
            capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return True        # cannot tell; do not throw away a working certificate
    return all(address in text for address in addresses)


def _write_certificate(certificate: Path, key: Path, addresses: list[str]) -> bool:
    """Make the certificate in Python, with no external program.

    Windows has no openssl, and asking somebody to install one before they can
    photograph a page would sink the whole thing. This is the same certificate
    either way; it is only the tool that differs.
    """
    try:
        return _build_certificate(certificate, key, addresses)
    except BaseException as exc:
        # BaseException, not Exception, and that is not over-caution. A
        # cryptography whose compiled half is missing raises pyo3's
        # PanicException, which derives from BaseException and sails straight
        # through `except Exception`. That is exactly how this machine's
        # system Python is installed, so it was not a hypothetical. Interrupts
        # are put back so Ctrl-C still stops the program.
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        log.warning("could not make a certificate in Python (%s); trying openssl", exc)
        return False


def _build_certificate(certificate: Path, key: Path, addresses: list[str]) -> bool:
    import datetime
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "HistoryLator")])

    entries: list[x509.GeneralName] = []
    for address in addresses:
        try:
            entries.append(x509.IPAddress(ipaddress.ip_address(address)))
        except ValueError:
            entries.append(x509.DNSName(address))

    now = datetime.datetime.now(datetime.timezone.utc)
    built = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName(entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(private, hashes.SHA256())
    )

    certificate.write_bytes(built.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(private.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ))
    return True


def _write_certificate_with_openssl(certificate: Path, key: Path,
                                    addresses: list[str]) -> bool:
    alt = ",".join(f"IP:{a}" if a[0].isdigit() else f"DNS:{a}" for a in addresses)
    try:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-keyout", str(key), "-out", str(certificate), "-days", "3650",
             "-subj", "/CN=HistoryLator", "-addext", f"subjectAltName={alt}"],
            check=True, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.warning("could not make a certificate with openssl: %s", exc)
        return False
    return True


def ensure_certificate(directory: Path) -> tuple[Path, Path] | None:
    """A self-signed certificate, made once and remade when the address moves.

    Needed for one reason: a phone browser will not give a page the camera
    unless the page came over HTTPS, or from localhost. A phone reaching this
    server over the house network is neither, so without a certificate the
    scanning page can only fall back to the phone's own camera app and loses
    the framing grid.

    Self-signed means the phone shows a warning the first time and has to be
    told to continue. That is the honest trade and it is stated on the page.
    """
    certificate = directory / "server.pem"
    key = directory / "server.key"
    addresses = [a.split("//")[1].split(":")[0] for a in local_addresses(0)]
    addresses = list(dict.fromkeys(addresses + ["localhost", "127.0.0.1"]))

    if certificate.exists() and key.exists() and certificate_covers(certificate, addresses):
        return certificate, key

    directory.mkdir(parents=True, exist_ok=True)
    if not _write_certificate(certificate, key, addresses):
        if not _write_certificate_with_openssl(certificate, key, addresses):
            return None
    try:
        key.chmod(0o600)
    except OSError:
        pass        # Windows does not have these permissions to set
    return certificate, key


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


def serve(host: str = "0.0.0.0", port: int = 8765,
          https_port: int | None = None) -> None:
    """Start every way in at once.

    Two listeners over the same running program, so they share one queue, one
    set of books and one pipeline. Plain HTTP for the computer, where the
    browser is on the same machine and a certificate would only add a warning
    to click through. HTTPS for the phone, where there is no choice: a phone
    browser will not open its camera for a page that did not arrive securely.

    Starting one and not the other was the old behaviour and it was a false
    choice. Photographing pages and checking them happen at the same time, by
    the same person, on two devices.
    """
    projects.PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    https_port = https_port if https_port is not None else port + 1

    listeners: list[tuple[str, int, ThreadingHTTPServer]] = []

    def listen(bind_port: int, secure: bool) -> ThreadingHTTPServer | None:
        try:
            httpd = ThreadingHTTPServer((host, bind_port), Handler)
        except OSError as exc:
            raise SystemExit(
                f"Could not start on port {bind_port}: {exc.strerror or exc}.\n"
                f"It may already be running. Open http://localhost:{port} to "
                f"check, or start on another port:  make start PORT={port + 10}"
            ) from exc
        httpd.daemon_threads = True
        if secure:
            pair = ensure_certificate(PROJECT_ROOT / "config" / "certificate")
            if pair is None:
                httpd.server_close()
                return None
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*pair)
            httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        listeners.append(("https" if secure else "http", bind_port, httpd))
        return httpd

    listen(port, secure=False)
    if https_port and not listen(https_port, secure=True):
        print("Could not make a certificate, so phones will not be able to use "
              "their camera here. Is openssl installed?\n")

    for _, _, httpd in listeners:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

    reachable = host not in ("127.0.0.1", "localhost")
    addresses = local_addresses(port) if reachable else [f"http://localhost:{port}"]
    lan = [a for a in addresses if "localhost" not in a]

    print("HistoryLator is running.\n")
    print(f"  On this computer     http://localhost:{port}")
    secure_port = next((p for scheme, p, _ in listeners if scheme == "https"), None)
    if reachable and lan and secure_port:
        host_only = lan[0].split("//")[1].split(":")[0]
        print(f"  On a phone           https://{host_only}:{secure_port}/scan")
        print("                       Self-signed, so the phone warns once. "
              "Continue past it.")
    elif reachable and lan:
        print(f"  On your network      {lan[0]}")

    print(f"\nBooks are in {projects.PROJECTS_DIR}")
    if reachable:
        print(
            "\n  Anyone who can reach these addresses can read and change the "
            "book.\n  There is no password. Do not forward these ports to the "
            "internet."
        )
    print("\nPress Ctrl-C to stop.")

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print("\nStopped. Everything typed was already saved.")
    finally:
        for _, _, httpd in listeners:
            httpd.shutdown()
            httpd.server_close()
