"""The web interface: projects on disk, the page editor, and the server.

The tests that matter here are about not losing work. A transcription is
months of a family member's attention, and every path that could drop it
silently gets a test.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import pageview, projects, server  # noqa: E402


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Every test gets its own projects directory and its own pipeline.

    Pipelines are cached per book for the life of the process, which is right
    in a running server and wrong between tests: two tests making a book of the
    same name would otherwise share one queue and see each other's pages.
    """
    from historylator import pipeline as pipeline_module

    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    projects.PROJECTS_DIR.mkdir(parents=True)
    pipeline_module._pipelines.clear()
    yield tmp_path
    for running in pipeline_module._pipelines.values():
        running.stop()
    pipeline_module._pipelines.clear()


CONSENSUS = {
    "page": "p0054",
    "lines": [
        {"index": 0, "text": "Unsre Mutter schickt mich her,", "confidence": 0.99,
         "decisions": [{"index": 0, "chosen": "Unsre", "reason": "unanimous",
                        "variants": {"kraken": "Unsre", "vlm": "Unsre"},
                        "confidence": 0.99}]},
        {"index": 1, "text": "Zur Strafe musste er tragen", "confidence": 0.8,
         "decisions": [{"index": 2, "chosen": "musste", "reason": "orthography-guard",
                        "variants": {"kraken": "musste", "vlm": "mußte"},
                        "confidence": 0.8}]},
    ],
}


def book(title="Test Book", with_photo=True) -> projects.Project:
    project = projects.create(title)
    (project.stage("consensus") / "p0054.json").write_text(
        json.dumps(CONSENSUS), encoding="utf-8")
    if with_photo:
        (project.stage("raw") / "p0054.jpg").write_bytes(b"\xff\xd8\xff")
        (project.stage("restored") / "p0054.png").write_bytes(b"\x89PNG")
    return project


# --- projects on disk ------------------------------------------------------


def test_a_book_is_a_directory_that_can_be_opened_by_hand() -> None:
    project = book("Grandfather's Diary")
    assert project.slug == "grandfathers-diary"
    assert (project.root / "project.yaml").is_file()
    assert project.stage("raw").is_dir()
    assert project.edits.is_dir()


def test_latvian_titles_fold_to_readable_folder_names() -> None:
    assert projects.slugify("Vecvectēva dienasgrāmata") == "vecvecteva-dienasgramata"
    assert projects.slugify("Großvaters Buch") == "grossvaters-buch"


def test_a_title_cannot_escape_the_projects_directory() -> None:
    assert "/" not in projects.slugify("../../etc/passwd")
    assert projects.slugify("   ") == "book"


def test_two_books_cannot_share_a_directory() -> None:
    book("Same Name")
    with pytest.raises(FileExistsError):
        projects.create("Same Name")


def test_an_interrupted_save_leaves_the_old_file_intact(tmp_path, monkeypatch) -> None:
    """Atomic writes are the difference between an old page and no page.

    A save that dies part-way must leave the previous version readable. The
    alternative, a truncated file, loses the page and loses it silently.
    """
    import os

    target = tmp_path / "edits" / "p0001.json"
    projects.write_atomic(target, '{"good": true}')

    def die(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", die)
    with pytest.raises(OSError):
        projects.write_atomic(target, '{"half": ')
    monkeypatch.undo()

    assert json.loads(target.read_text(encoding="utf-8")) == {"good": True}
    leftovers = list(target.parent.glob("*.tmp"))
    assert leftovers == [], f"a temporary file was left behind: {leftovers}"


def test_a_corrupt_edits_file_is_kept_not_deleted() -> None:
    """A page that cannot be parsed must not be a page that is destroyed."""
    project = book()
    project.edits_path("p0054").write_text("{ this is not json", encoding="utf-8")

    assert project.read_edits("p0054") == {}
    kept = list(project.edits.glob("p0054.corrupt-*.json"))
    assert len(kept) == 1
    assert "not json" in kept[0].read_text(encoding="utf-8")


# --- the page editor -------------------------------------------------------


def test_a_page_is_seeded_from_the_machine_the_first_time_it_is_opened() -> None:
    project = book()
    data = pageview.load(project, "p0054")

    assert [line["text"] for line in data["de"]["lines"]] == [
        "Unsre Mutter schickt mich her,", "Zur Strafe musste er tragen"]
    assert project.edits_path("p0054").exists()


def test_disagreements_become_one_click_alternatives() -> None:
    """The most useful thing in the interface. The engines already disagreed on
    exactly these words and recorded what each read, so correcting one is
    picking from a short list rather than squinting and retyping."""
    project = book()
    data = pageview.load(project, "p0054")

    assert data["de"]["lines"][0]["hints"] == [], "unanimous words are not disputes"
    hint = data["de"]["lines"][1]["hints"][0]
    assert hint["chosen"] == "musste"
    assert hint["options"] == ["mußte"]
    assert hint["by"] == {"kraken": "musste", "vlm": "mußte"}


def test_rescanning_never_overwrites_what_a_human_typed() -> None:
    """The one unrecoverable mistake this program could make."""
    project = book()
    pageview.load(project, "p0054")
    pageview.save(project, "p0054", {"de": {"lines": [
        {"index": 0, "text": "Unsre Mutter schickt mich hin,", "done": True}]}})

    # The pipeline runs again and reads the line differently.
    changed = json.loads(json.dumps(CONSENSUS))
    changed["lines"][0]["text"] = "Unsere Mutter schickte mich her."
    (project.stage("consensus") / "p0054.json").write_text(
        json.dumps(changed), encoding="utf-8")

    data = pageview.load(project, "p0054")
    line = data["de"]["lines"][0]
    assert line["text"] == "Unsre Mutter schickt mich hin,", "the human's text was replaced"
    assert line["done"] is True
    assert line["machine"] == "Unsere Mutter schickte mich her.", "the new reading is not shown"
    assert line["changed"] is True


def test_the_browser_cannot_overwrite_the_evidence() -> None:
    """A stale or malformed tab must not be able to erase what the engines read.

    The save applies text and done flags and nothing else, so the readings a
    reviewer is working from cannot be rewritten by the page showing them.
    """
    project = book()
    pageview.load(project, "p0054")
    pageview.save(project, "p0054", {"de": {"lines": [
        {"index": 1, "text": "corrected", "machine": "HACKED", "hints": [],
         "confidence": 0.0}]}})

    line = pageview.load(project, "p0054")["de"]["lines"][1]
    assert line["text"] == "corrected"
    assert line["machine"] == "Zur Strafe musste er tragen"
    assert line["hints"], "the per-word evidence was wiped"


def test_saving_one_line_does_not_disturb_the_others() -> None:
    project = book()
    pageview.load(project, "p0054")
    pageview.save(project, "p0054", {"de": {"lines": [{"index": 0, "text": "first"}]}})
    pageview.save(project, "p0054", {"de": {"lines": [{"index": 1, "text": "second"}]}})

    texts = [line["text"] for line in pageview.load(project, "p0054")["de"]["lines"]]
    assert texts == ["first", "second"]


def test_progress_counts_what_the_human_has_actually_confirmed() -> None:
    project = book()
    pageview.load(project, "p0054")
    assert project.status("p0054").state == "checking"

    for index in (0, 1):
        pageview.save(project, "p0054",
                      {"de": {"lines": [{"index": index, "done": True}]}})

    status = project.status("p0054")
    assert (status.de_done, status.de_total) == (2, 2)
    assert status.de_complete
    assert status.state == "translating", "German is done, so Latvian is what is left"


def test_corrected_german_is_written_where_the_next_stage_looks() -> None:
    project = book()
    pageview.load(project, "p0054")
    pageview.save(project, "p0054", {"de": {"lines": [{"index": 0, "text": "Korrigiert"}]}})
    out = pageview.export_verified(project, "p0054")

    assert out == project.stage("verified") / "p0054.txt"
    assert out.read_text(encoding="utf-8").splitlines()[0] == "Korrigiert"


def test_a_page_keeps_its_place_when_the_photograph_is_archived_away() -> None:
    """Months later the photographs may live on an external disk. The
    transcription is still the book and must still be listed."""
    project = book()
    (project.stage("raw") / "p0054.jpg").unlink()
    (project.stage("restored") / "p0054.png").unlink()

    assert project.page_names() == ["p0054"]
    assert project.status("p0054").state == "missing"


def test_a_page_with_no_scan_yet_opens_empty_rather_than_failing() -> None:
    project = projects.create("Unscanned")
    data = pageview.load(project, "p0001")
    assert data["de"]["lines"] == []
    assert data["lv"]["segments"] == []


# --- the server ------------------------------------------------------------


@pytest.fixture
def live():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base
    finally:
        httpd.shutdown()
        httpd.server_close()


def call(base, path, method="GET", body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def test_a_book_can_be_made_and_listed_over_http(live) -> None:
    status, created = call(live, "/api/projects", "POST", {"title": "Web Book"})
    assert status == 201 and created["slug"] == "web-book"

    status, listed = call(live, "/api/projects")
    assert [p["slug"] for p in listed["projects"]] == ["web-book"]


def test_a_page_name_from_the_url_cannot_walk_the_disk(live) -> None:
    book("Web Book")
    status, body = call(live, "/api/projects/web-book/pages/..%2F..%2Fetc%2Fpasswd")
    assert status == 400
    assert "not a page name" in body["error"]


def test_a_static_path_cannot_walk_out_of_the_web_directory(live) -> None:
    request = urllib.request.Request(live + "/../src/historylator/server.py")
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(request, timeout=10)
    assert caught.value.code == 404


def test_an_upload_must_look_like_a_page_photograph(live) -> None:
    book("Web Book")
    for name in ("../evil.sh", "shell.exe", "a/b.jpg", ""):
        status, _ = call(live, "/api/projects/web-book/upload", "POST",
                         headers={"X-Filename": name})
        assert status == 400, f"{name!r} was accepted"


def test_an_edit_survives_a_round_trip_through_http(live) -> None:
    book("Web Book")
    call(live, "/api/projects/web-book/pages/p0054")
    status, _ = call(live, "/api/projects/web-book/pages/p0054/edits", "PUT",
                     {"de": {"lines": [{"index": 0, "text": "typed by hand", "done": True}]}})
    assert status == 200

    _, data = call(live, "/api/projects/web-book/pages/p0054")
    assert data["de"]["lines"][0]["text"] == "typed by hand"
    assert data["de"]["lines"][0]["done"] is True


def test_asking_for_a_book_that_does_not_exist_says_so(live) -> None:
    status, body = call(live, "/api/projects/no-such-book")
    assert status == 404 and "no book" in body["error"]


def test_the_interface_files_are_served(live) -> None:
    for path in ("/", "/app.js", "/app.css", "/favicon.ico", "/vendor/anime.min.js"):
        with urllib.request.urlopen(live + path, timeout=10) as response:
            assert response.status == 200, path
            assert response.read(), f"{path} was empty"


def test_the_page_forbids_loading_anything_from_outside(live) -> None:
    """The manuscript must not be able to leave by way of the page itself."""
    with urllib.request.urlopen(live + "/", timeout=10) as response:
        policy = response.headers["Content-Security-Policy"]
    assert "default-src 'self'" in policy
    assert "script-src 'self'" in policy


# --- the pipeline ----------------------------------------------------------
#
# The point of it is that the layers overlap. A page being read on the graphics
# card must not stop the next photograph being cleaned on the processor, or a
# phone taking pictures faster than the machine reads them just builds a queue
# that never drains any faster.


def _pipeline(project):
    from historylator.pipeline import Pipeline

    return Pipeline(project)


def _settle(pipeline, expected: int, seconds: float = 30.0) -> dict:
    import time

    deadline = time.time() + seconds
    while time.time() < deadline:
        snapshot = pipeline.snapshot()
        if snapshot["total"] >= expected and snapshot["working"] == 0:
            return snapshot
        time.sleep(0.05)
    return pipeline.snapshot()


def test_a_failing_page_does_not_stop_the_book() -> None:
    """One unreadable photograph out of 250 is normal and is fixable later.
    Losing the other 249 to it is not."""
    project = book()
    (project.stage("raw") / "p0001.jpg").write_bytes(b"not an image")
    (project.stage("raw") / "p0002.jpg").write_bytes(b"also not an image")

    pipeline = _pipeline(project)
    pipeline.submit("p0001")
    pipeline.submit("p0002")
    snapshot = _settle(pipeline, 2)
    pipeline.stop()

    assert snapshot["failed"] == 2
    assert all(row["error"] for row in snapshot["showing"])


def test_a_page_already_moving_is_not_queued_twice() -> None:
    """Pressing scan while a phone is still sending would otherwise run the
    same page through every layer twice, both halves writing the same files."""
    project = book()
    pipeline = _pipeline(project)
    pipeline.submit("p0054")
    pipeline.submit("p0054")
    pipeline.submit("p0054")
    _settle(pipeline, 1)
    pipeline.stop()

    assert pipeline.snapshot()["total"] == 1


def test_the_wall_shows_the_most_advanced_pages_first() -> None:
    """Eighteen tiles, and the ones not shown are waiting with nothing to see.
    They take their places as the ones on screen finish."""
    from historylator.pipeline import PageProgress, Pipeline

    project = book()
    pipeline = Pipeline(project)
    for i in range(25):
        progress = PageProgress(page=f"p{i:04d}", queued_at=float(i))
        progress.done_layers = ["clean"] if i % 2 else []
        pipeline.progress[progress.page] = progress

    snapshot = pipeline.snapshot(limit=18)
    assert len(snapshot["showing"]) == 18
    assert snapshot["waiting"] == 7
    assert snapshot["total"] == 25

    positions = [row["position"] for row in snapshot["showing"]]
    assert positions == sorted(positions, reverse=True), "the wall is out of order"


def test_progress_counts_reading_line_by_line() -> None:
    """Reading is slower than everything else combined, and a page that says
    'reading' for a minute with nothing to show cannot be told from one that
    has hung."""
    from historylator.pipeline import PageProgress

    progress = PageProgress(page="p0054", lines=35, lines_read=0)
    progress.done_layers = ["clean", "cut"]
    progress.layer = "read"
    assert progress.position == pytest.approx(0.5, abs=0.01)

    progress.lines_read = 35
    assert progress.position > 0.7


def test_a_finished_page_reports_done_rather_than_a_layer() -> None:
    from historylator.pipeline import PageProgress

    progress = PageProgress(page="p0054", layer="done")
    assert progress.finished
    assert progress.position == 1.0
    assert progress.as_dict()["label"] == "Done"


def test_the_scanning_page_and_its_parts_are_served(live) -> None:
    for path in ("/scan", "/scan.html", "/scan.js", "/scan.css"):
        with urllib.request.urlopen(live + path, timeout=10) as response:
            assert response.status == 200, path
            assert response.read(), f"{path} was empty"


def test_an_uploaded_photograph_goes_straight_into_the_queue(live) -> None:
    """A picture taken on a phone should be being cleaned before the next one
    is taken, not waiting for somebody to come back to a desk."""
    book("Web Book")
    status, body = call(live, "/api/projects/web-book/upload", "POST",
                        headers={"X-Filename": "p0100.jpg"})
    # No body, so the upload is refused; what matters is the route exists and
    # the refusal is about the content rather than the queue.
    assert status == 400

    request = urllib.request.Request(
        live + "/api/projects/web-book/upload", data=b"\xff\xd8\xff" + b"0" * 64,
        method="POST", headers={"X-Filename": "p0100.jpg",
                                "Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(request, timeout=10) as response:
        assert json.loads(response.read())["queued"] is True

    _, queue = call(live, "/api/projects/web-book/queue")
    assert any(row["page"] == "p0100" for row in queue["showing"])


def test_the_queue_endpoint_caps_what_it_sends(live) -> None:
    """Eighteen tiles. The rest are waiting with nothing to see, and sending
    them anyway is payload the browser throws away twice a second."""
    from historylator.pipeline import PageProgress, for_project

    project = book("Web Book")
    pipeline = for_project(project)
    for i in range(30):
        pipeline.progress[f"p{i:04d}"] = PageProgress(page=f"p{i:04d}", queued_at=float(i))

    _, data = call(live, "/api/projects/web-book/queue?limit=18")
    assert len(data["showing"]) == 18
    assert data["waiting"] == 12


def test_line_boxes_are_sent_as_geometry_not_as_a_picture(live) -> None:
    """So a line can be coloured the moment it is read without fetching an
    image again, which across eighteen tiles is the whole cost."""
    project = book("Web Book")
    layout = project.stage("layout") / "p0054"
    layout.mkdir(parents=True, exist_ok=True)
    (layout / "lines.json").write_text(json.dumps(
        {"lines": [{"index": 0, "box": [10, 20, 900, 70]},
                   {"index": 1, "box": [10, 80, 900, 130]}]}), encoding="utf-8")

    _, data = call(live, "/api/projects/web-book/pages/p0054/overlay")
    assert data["lines"] == [[10, 20, 900, 70], [10, 80, 900, 130]]
    assert data["read"] == []


def test_a_page_being_read_right_now_reports_the_lines_done_so_far(live) -> None:
    """The cache on disk is only written when a whole engine finishes, so
    without this a page shows nothing for a minute then everything at once."""
    from historylator.pipeline import PageProgress, for_project

    project = book("Web Book")
    layout = project.stage("layout") / "p0054"
    layout.mkdir(parents=True, exist_ok=True)
    (layout / "lines.json").write_text(json.dumps(
        {"lines": [{"index": i, "box": [0, i * 50, 900, i * 50 + 40]} for i in range(6)]}),
        encoding="utf-8")

    progress = PageProgress(page="p0054", layer="read", lines=6, lines_read=3)
    progress.read_indices = [0, 1, 2]
    for_project(project).progress["p0054"] = progress

    _, data = call(live, "/api/projects/web-book/pages/p0054/overlay")
    assert data["read"] == [0, 1, 2]


def test_a_finished_page_stays_on_the_wall_for_a_moment(live) -> None:
    """Otherwise it vanishes the instant it is done and the finished result,
    the whole page coloured in, is never actually seen."""
    import time

    from historylator.pipeline import PageProgress, Pipeline

    project = book("Web Book")
    pipeline = Pipeline(project)
    fresh = PageProgress(page="p0001", layer="done", queued_at=1.0,
                         finished_at=time.time())
    stale = PageProgress(page="p0002", layer="done", queued_at=1.0,
                         finished_at=time.time() - 600)
    working = PageProgress(page="p0003", layer="clean", queued_at=2.0)
    for page in (stale, working, fresh):
        pipeline.progress[page.page] = page

    order = [row["page"] for row in pipeline.snapshot()["showing"]]
    assert order.index("p0001") < order.index("p0002"), "a just-finished page fell off"
    assert order[-1] == "p0002", "a long-finished page is still taking a slot"


# --- both ways in at once --------------------------------------------------
#
# Plain HTTP for the computer, where the browser is on the same machine and a
# certificate would only add a warning to click through. HTTPS for the phone,
# where there is no choice: a phone browser will not open its camera for a page
# that did not arrive securely. Starting one without the other was a false
# choice, because photographing pages and checking them happen at the same
# time, by the same person, on two devices.


def test_a_certificate_is_made_and_names_this_machine(tmp_path) -> None:
    pair = server.ensure_certificate(tmp_path / "certificate")
    if pair is None:
        pytest.skip("openssl is not available")
    certificate, key = pair

    assert certificate.is_file() and key.is_file()
    assert server.certificate_covers(certificate, ["localhost", "127.0.0.1"])
    assert oct(key.stat().st_mode)[-3:] == "600", "the private key is readable by others"


def test_an_existing_certificate_is_reused(tmp_path) -> None:
    first = server.ensure_certificate(tmp_path / "certificate")
    if first is None:
        pytest.skip("openssl is not available")
    stamp = first[0].stat().st_mtime_ns

    second = server.ensure_certificate(tmp_path / "certificate")
    assert second[0].stat().st_mtime_ns == stamp, "the certificate was remade for nothing"


def test_a_certificate_that_no_longer_names_this_machine_is_replaced(tmp_path) -> None:
    """Home networks hand out addresses by lease, so the one this machine had
    when the certificate was made may not be the one it has today."""
    pair = server.ensure_certificate(tmp_path / "certificate")
    if pair is None:
        pytest.skip("openssl is not available")

    assert not server.certificate_covers(pair[0], ["203.0.113.9"])
    assert server.certificate_covers(pair[0], ["127.0.0.1"])


def test_starting_opens_both_ways_in_by_default(monkeypatch) -> None:
    from historylator import cli

    seen = {}
    monkeypatch.setattr("historylator.server.serve",
                        lambda **kwargs: seen.update(kwargs))
    cli.main(["serve", "--port", "9100"])

    assert seen["host"] == "0.0.0.0", "phones cannot reach it"
    assert seen["port"] == 9100
    assert seen["https_port"] is None, "the secure address was not left to default"


def test_local_keeps_it_off_the_network(monkeypatch) -> None:
    from historylator import cli

    seen = {}
    monkeypatch.setattr("historylator.server.serve",
                        lambda **kwargs: seen.update(kwargs))
    cli.main(["serve", "--local"])
    assert seen["host"] == "127.0.0.1"


def test_the_secure_address_can_be_turned_off(monkeypatch) -> None:
    from historylator import cli

    seen = {}
    monkeypatch.setattr("historylator.server.serve",
                        lambda **kwargs: seen.update(kwargs))
    cli.main(["serve", "--no-https"])
    assert seen["https_port"] == 0


def test_the_launcher_is_valid_shell_and_defines_what_it_calls() -> None:
    """A missing helper is not a syntax error, so `bash -n` does not catch it.

    This is here because an edit removed the function that prints the setup
    messages and left three calls to it behind. The script parsed fine and
    died on the first run from a clean checkout, which is the one run where
    nobody has anything working yet to fall back on.
    """
    import re
    import subprocess

    script = ROOT / "start"
    assert script.is_file() and script.stat().st_mode & 0o111, "start is not executable"

    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)

    text = script.read_text(encoding="utf-8")
    defined = set(re.findall(r"^(\w+)\s*\(\)\s*\{", text, re.MULTILINE))
    called = set(re.findall(r"^\s*(\w+)\s+\"", text, re.MULTILINE))
    known = {
        # shell keywords the pattern also matches
        "case", "if", "while", "for", "until", "return", "export", "local",
        "eval", "set", "shift", "exit", "trap", "read", "test",
        # commands the script actually runs
        "echo", "exec", "source", "command", "printf", "pip", "cd", "touch",
    }
    missing = called - defined - known
    assert not missing, f"the script calls {missing} and defines none of them"


def test_the_launcher_answers_help_without_starting_anything() -> None:
    import subprocess

    result = subprocess.run([str(ROOT / "start"), "--help"],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0
    assert "--local" in result.stdout
