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
    """Every test gets its own projects directory."""
    monkeypatch.setattr(projects, "PROJECTS_DIR", tmp_path / "projects")
    projects.PROJECTS_DIR.mkdir(parents=True)
    yield tmp_path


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


# --- the scan job ----------------------------------------------------------


def test_a_failing_page_does_not_stop_the_book() -> None:
    """One unreadable photograph out of 250 is normal and is fixable later.
    Losing the other 249 to it is not."""
    from historylator.jobs import Runner

    project = book()
    (project.stage("raw") / "p0001.jpg").write_bytes(b"not an image")
    runner = Runner()
    job = runner.start_scan(project, ["p0001", "p0002"])

    for _ in range(100):
        if job.state != "running":
            break
        time.sleep(0.05)

    assert job.state == "done"
    assert job.done == 2, "the second page was skipped after the first failed"
    assert len(job.errors) == 2


def test_a_second_scan_of_the_same_book_is_refused() -> None:
    from historylator.jobs import Job, Runner

    project = book()
    runner = Runner()
    runner._jobs[project.slug] = Job(state="running")
    with pytest.raises(RuntimeError, match="already being scanned"):
        runner.start_scan(project)


def test_the_running_job_reports_something_a_person_can_read() -> None:
    from historylator.jobs import Job

    job = Job(total=10, done=4, state="running", started=time.time() - 20,
              page="p0004", step="Reading the handwriting")
    report = job.as_dict()
    assert report["done"] == 4 and report["total"] == 10
    assert report["remaining"] > 0, "no estimate of how long is left"


def test_the_job_log_cannot_grow_without_limit() -> None:
    """250 pages of notes nobody reads, downloaded on every poll."""
    from historylator.jobs import Job

    job = Job()
    for i in range(500):
        job.note(f"message {i}")
    assert len(job.messages) <= 40
    assert job.messages[-1] == "message 499"


def test_an_alternative_that_would_modernise_the_spelling_says_so() -> None:
    """The reviewer decides, but should not have to remember which spelling is
    the writer's own.

    An engine reading "mußte" where the writer wrote "musste" is offering a
    correction the adjudicator already refused on purpose. Offering it silently
    turns the orthography guard into something one tired click undoes.
    """
    project = book()
    hint = pageview.load(project, "p0054")["de"]["lines"][1]["hints"][0]

    assert hint["options"] == ["mußte"]
    assert "musste" in hint["notes"]["mußte"]
    assert "modern" in hint["notes"]["mußte"]


def test_an_ordinary_disagreement_carries_no_such_warning() -> None:
    """Marking everything urgent is the same as marking nothing."""
    project = book()
    consensus = json.loads(json.dumps(CONSENSUS))
    consensus["lines"][1]["decisions"][0] = {
        "index": 0, "chosen": "Kreisstadt", "reason": "majority",
        "variants": {"kraken": "Kreisstadt", "vlm": "Kreisstatt"}, "confidence": 0.7}
    (project.stage("consensus") / "p0054.json").write_text(
        json.dumps(consensus), encoding="utf-8")

    hint = pageview.load(project, "p0054")["de"]["lines"][1]["hints"][0]
    assert hint["options"] == ["Kreisstatt"]
    assert hint["notes"] == {}
