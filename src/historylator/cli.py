"""Command line entry points, one per pipeline stage."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2

from .config import DATA_DIR, PROJECT_ROOT, project
from .restore import restore_page


def data_root(args: argparse.Namespace) -> Path:
    """Where this command's stages read and write.

    Without `--book` that is the repository's own `data/`, which is where the
    single fixture page lives and where these stages have always worked.

    With it, the stages act on a book made through the website, which keeps
    everything under `projects/<book>/`. They are two different places and
    nothing joined them: a book photographed on a phone was invisible to
    `make translate`, which ran happily on the fixture instead and reported
    success. The book's own settings are loaded too, so a book set up for the
    offline profile is not translated with the full one's models.
    """
    slug = getattr(args, "book", None)
    if not slug:
        return DATA_DIR

    from . import projects as projects_module

    book = projects_module.load(slug)
    if book is None:
        known = ", ".join(p.slug for p in projects_module.listing()) or "none yet"
        raise SystemExit(f"no book called {slug!r}. Books here: {known}")

    if book.config_path.exists():
        os.environ["HISTORYLATOR_CONFIG"] = str(book.config_path)
        project.cache_clear()
    return book.data


def cmd_restore(args: argparse.Namespace) -> int:
    src_dir = Path(args.input or data_root(args) / "00_raw")
    out_dir = Path(args.output or data_root(args) / "01_normalized")
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = sorted(
        p for p in src_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if not pages:
        print(f"no page images in {src_dir}", file=sys.stderr)
        return 1

    cfg = project().get("restore", {})
    flagged = 0
    for path in pages:
        try:
            image, report = restore_page(path, cfg)
        except Exception as exc:  # a bad page must not stop the batch
            print(f"{path.name}: FAILED {exc}", file=sys.stderr)
            flagged += 1
            continue

        cv2.imwrite(str(out_dir / f"{path.stem}.png"), image)
        print(report.summary())
        for warning in report.warnings:
            print(f"    ! {warning}")
            flagged += 1

    print(f"\n{len(pages)} page(s) restored -> {out_dir}")
    if flagged:
        print(f"{flagged} warning(s). Review these before shooting the rest.")
    return 0




def cmd_layout(args: argparse.Namespace) -> int:
    from .layout import layout_page, write_lines

    src_dir = Path(args.input or data_root(args) / "01_normalized")
    out_dir = Path(args.output or data_root(args) / "02_layout")
    pages = sorted(p for p in src_dir.glob("*.png"))
    if not pages:
        print(f"no restored pages in {src_dir}; run `make restore` first", file=sys.stderr)
        return 1

    cfg = project().get("layout", {})
    flagged = 0
    for path in pages:
        page, report = layout_page(path, cfg)
        write_lines(page, report, out_dir)
        print(report.summary())
        for warning in report.warnings:
            print(f"    ! {warning}")
            flagged += 1

    print(f"\n{len(pages)} page(s) segmented -> {out_dir}")
    if flagged:
        print(f"{flagged} warning(s). Look at the line boxes before transcribing.")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    """Build the offline review file from adjudicated output."""
    import json

    from .review import ReviewItem, write_review

    source = Path(args.input or data_root(args) / "04_consensus")
    queue: list[ReviewItem] = []
    for path in sorted(source.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for raw in data.get("review_items", []):
            queue.append(ReviewItem(**raw))

    if not queue:
        print(f"nothing to review in {source}", file=sys.stderr)
        return 1

    out = write_review(queue, Path(args.output or "review/queue.html"),
                       args.title or "HistoryLator", args.key or "queue")
    print(f"{len(queue)} item(s) -> {out} ({out.stat().st_size // 1024} KB)")
    print("Send this one file. It opens by double-clicking; nothing to install.")
    return 0




def cmd_capture(args: argparse.Namespace) -> int:
    from .capture import check_session, write_manifest

    src = Path(args.input or data_root(args) / "00_raw")
    report = check_session(src, project().get("capture", {}))
    if not report.checks:
        print(f"no photographs in {src}", file=sys.stderr)
        return 1

    for check in report.checks:
        print(check.summary())
        for reason in check.rejections:
            print(f"    reject: {reason}")
        for warning in check.warnings:
            print(f"    warn:   {warning}")

    for warning in report.exif_warnings:
        print(f"\n! {warning}")

    manifest = write_manifest(report, src / "capture-manifest.json")
    print(f"\n{report.reshoot_list()}")
    print(f"manifest: {manifest}")
    return 1 if report.rejected else 0


def cmd_htr(args: argparse.Namespace) -> int:
    from .transcribe import find_manifests, transcribe_page

    layout_dir = Path(args.input or data_root(args) / "02_layout")
    htr_dir = Path(args.output or data_root(args) / "03_htr")
    manifests = find_manifests(layout_dir)
    if not manifests:
        print(f"no segmented pages in {layout_dir}; run `make layout` first", file=sys.stderr)
        return 1

    cfg = project().get("htr", {})
    order = list(cfg.get("engines", ["kraken", "vlm"]))
    print(f"engines: {' -> '.join(order)} (loaded one at a time)")

    failures = 0
    unread: list[str] = []
    for manifest in manifests:
        readings = transcribe_page(manifest, htr_dir, order, cfg, force=args.force)
        got = {name: len(lines) for name, lines in readings.readings.items()}
        print(f"{readings.page}: {got or 'nothing read'}")
        for error in readings.errors[:5]:
            print(f"    ! {error}")
        failures += len(readings.errors)
        if not readings.readings:
            unread.append(readings.page)

    done = len(manifests) - len(unread)
    print(f"\n{done} of {len(manifests)} page(s) transcribed -> {htr_dir}")
    if failures:
        print(f"{failures} engine error(s).")

    # Exiting 0 here is what let a run with no models installed report
    # success over blank output. A page no engine could read is a failed
    # page, and `make htr` has to say so loudly enough to stop a batch.
    if unread:
        print(
            f"\n{len(unread)} page(s) could not be read by any engine: "
            f"{', '.join(unread[:8])}{' ...' if len(unread) > 8 else ''}\n"
            "Nothing was written for them and adjudication would produce "
            "blank pages. Run `make doctor` to see what is missing.",
            file=sys.stderr)
        return 1
    return 0


def cmd_adjudicate(args: argparse.Namespace) -> int:
    from .transcribe import adjudicate_page, estimate_cost, find_manifests

    layout_dir = Path(args.layout or data_root(args) / "02_layout")
    htr_dir = Path(args.input or data_root(args) / "03_htr")
    out_dir = Path(args.output or data_root(args) / "04_consensus")

    manifests = find_manifests(layout_dir)
    if not manifests:
        print(f"no segmented pages in {layout_dir}", file=sys.stderr)
        return 1

    total_calls = 0
    for manifest in manifests:
        try:
            stats = adjudicate_page(manifest, htr_dir, out_dir,
                                    use_tiebreak=not args.no_tiebreak)
        except FileNotFoundError as exc:
            print(f"{manifest.parent.name}: {exc}", file=sys.stderr)
            continue
        total_calls += stats["tiebreak_calls"]
        print(
            f"{stats['page']}: {stats['words']} words, "
            f"{stats['disputed_words']} disputed ({stats['disagreement_rate']:.1%}), "
            f"{stats['lines_needing_review']} line(s) for review"
        )
        print(f"    {stats['by_reason']}")

    print(f"\nwritten -> {out_dir}")
    if total_calls:
        print(f"tiebreaker: {estimate_cost(total_calls)}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .holdout import resolve
    from .ingest import count_groundtruth, ingest_review

    answers = Path(args.answers)
    if not answers.exists():
        print(f"no such review file: {answers}", file=sys.stderr)
        return 1

    root = data_root(args)
    verified_dir = Path(args.output or root / "05_verified")

    # Resolved from where the verified text is actually going, not from the
    # default data root. Passing explicit paths used to leave the holdout
    # looking in the wrong book, find nothing, and write training pairs for a
    # page that was supposed to be protected. The guard failed silently,
    # which is the one way this guard must never fail.
    held_out, reason = resolve(verified_dir.parent)
    if held_out:
        print(f"held out ({reason}): {', '.join(held_out)}")
    else:
        # Said out loud, because it means nothing here is being protected.
        print(f"no held-out pages ({reason})")

    groundtruth = Path(args.groundtruth or PROJECT_ROOT / "groundtruth")
    try:
        result = ingest_review(
            answers,
            Path(args.consensus or root / "04_consensus"),
            verified_dir,
            groundtruth,
            Path(args.layout or root / "02_layout"),
            force=args.force,
            held_out=held_out,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(result.summary())
    for warning in result.warnings:
        print(f"    ! {warning}")
    if result.changed_lines:
        print(f"    changed lines: {result.changed_lines}")

    pages, lines = count_groundtruth(groundtruth)
    print(f"\nground truth now: {pages} page(s), {lines} line(s)")
    for milestone in project().get("train", {}).get("retrain_at_verified_pages", []):
        if pages >= milestone:
            print(f"past the {milestone}-page mark; worth re-running `make train`")
            break
    return 0




def cmd_compose(args: argparse.Namespace) -> int:
    from .compose import compose_all

    paragraphs = compose_all(
        Path(args.input or data_root(args) / "05_verified"),
        Path(args.layout or data_root(args) / "02_layout"),
        Path(args.output or data_root(args) / "06_reading"),
    )
    if not paragraphs:
        print("no verified pages to compose; run `make ingest` first", file=sys.stderr)
        return 1

    flagged = [p for p in paragraphs if p.confidence < 1.0]
    print(f"{len(paragraphs)} paragraph(s) from "
          f"{len({pg for p in paragraphs for pg in p.pages})} page(s)")
    for paragraph in flagged:
        print(f"    ? {paragraph.anchor}: {paragraph.notes[0]}")
    if flagged:
        print(f"\n{len(flagged)} boundary/ies uncertain. These affect translation "
              "context only; the diplomatic text keeps the writer's lineation.")
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    import json as _json

    from .backends import build_backends, build_context_judge
    from .evalloop import run_loop
    from .translate import segment_text, translate_segment

    reading = Path(args.input or data_root(args) / "06_reading") / "reading.json"
    if not reading.exists():
        print(f"no composed text at {reading}; run `make compose` first", file=sys.stderr)
        return 1

    data = _json.loads(reading.read_text(encoding="utf-8"))
    paragraphs = [p["text"] for p in data["paragraphs"]]
    anchors = [p["anchor"] for p in data["paragraphs"]]

    cfg = project().get("translate", {})
    verify_cfg = cfg.get("verify", {}) or {}
    looping = bool(verify_cfg.get("enabled", False)) and not args.no_verify

    draft, check = build_backends(cfg)
    context_judge = build_context_judge(cfg)
    segments = segment_text(paragraphs, int(cfg.get("context_paragraphs", 2)))

    out_dir = Path(args.output or data_root(args) / "07_translation") / "lv_raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    if looping and check is None:
        print("translate.verify is enabled but no check model is configured; "
              "the judges cannot run", file=sys.stderr)
        return 1
    if looping:
        print(f"three-stage loop, up to {verify_cfg.get('max_rounds', 3)} rounds "
              f"per segment")

    results, flagged = [], 0
    for segment, anchor in zip(segments, anchors):
        if looping:
            loop = run_loop(segment, draft, check, context_judge, cfg=cfg)
            result = loop.translation
            if result is None or not loop.text:
                result = result or translate_segment(segment, draft, None, cfg=cfg)
            elif result.text != loop.text:
                # A later round won. The round-one record travelled with the
                # first draft, so its glossary and validation results describe
                # text that is no longer being kept; recomputing them is the
                # difference between a truthful report and a stale one.
                from .config import glossary as _glossary
                from .validate import validate_latvian as _validate

                result.text = loop.text
                result.passes.append(f"loop:round{len(loop.rounds)}")
                result.missing_terms = _glossary().missing_terms(
                    result.source, loop.text, cfg.get("target", "lv"))
                result.validation = _validate(result.source, loop.text)
        else:
            loop = None
            result = translate_segment(segment, draft, check, cfg=cfg)

        # An unreachable model server fails identically for every segment.
        # Reporting it once and stopping beats several hundred copies of the
        # same line, and nothing useful is produced by carrying on.
        unreachable = list(result.warnings) + (list(loop.warnings) if loop else [])
        if any("cannot reach" in w for w in unreachable):
            print(f"{unreachable[0]}", file=sys.stderr)
            print("Start the model server, then re-run `make translate`.",
                  file=sys.stderr)
            return 1

        results.append((anchor, result, loop))
        if loop is not None:
            print(f"  {anchor}: {loop.summary()}")
            for issue in loop.outstanding:
                print(f"      ! {issue.line()[:110]}")
            if loop.needs_human:
                flagged += 1
                continue
        if result.needs_review:
            flagged += 1
            print(f"    ? {anchor}: {'; '.join(result.warnings + result.missing_terms)[:90]}")

    lines = []
    for anchor, result, loop in results:
        header = f"### {anchor}"
        if loop is not None and loop.needs_human:
            header += f"  [{loop.stopped.replace('_', ' ')}]"
        block = f"{header}\n\n> {result.source}\n\n{result.text}\n"
        if loop is not None and loop.outstanding:
            block += "\n" + "\n".join(f"- {i.line()}" for i in loop.outstanding) + "\n"
        lines.append(block)
    (out_dir / "lv_raw.md").write_text("\n---\n\n".join(lines), encoding="utf-8")
    (out_dir / "lv_raw.json").write_text(
        _json.dumps([
            {"anchor": a, "source": r.source, "text": r.text, "passes": r.passes,
             "missing_terms": r.missing_terms, "warnings": r.warnings,
             "divergence": r.divergence,
             "verify": _loop_record(loop)}
            for a, r, loop in results
        ], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n{len(results)} segment(s) -> {out_dir}")
    if flagged:
        print(f"{flagged} need review before the fluency pass.")
    return 0


def _loop_record(loop) -> dict | None:
    """The whole argument, so the human reviewer can see what was disputed.

    A paragraph the loop approved and one it gave up on look identical in the
    output text. The difference only exists here, so it is recorded in full
    rather than summarised: which round produced the kept text, what each judge
    said, and what was still outstanding when the loop stopped.
    """
    if loop is None:
        return None
    return {
        "approved": loop.approved,
        "stopped": loop.stopped,
        "rounds": [
            {
                "number": rnd.number,
                "text": rnd.text,
                "mechanical": rnd.mechanical,
                "verdicts": [
                    {"stage": v.stage, "approved": v.approved,
                     "parse_failed": v.parse_failed, "discarded": v.discarded,
                     "who": v.who,
                     "issues": [
                         {"stage": i.stage, "severity": i.severity,
                          "de": i.source_span, "lv": i.target_span,
                          "problem": i.problem}
                         for i in v.issues
                     ]}
                    for v in rnd.verdicts
                ],
            }
            for rnd in loop.rounds
        ],
        "outstanding": [
            {"stage": i.stage, "severity": i.severity, "de": i.source_span,
             "lv": i.target_span, "problem": i.problem}
            for i in loop.outstanding
        ],
        "warnings": loop.warnings,
    }


def cmd_compare_vision(args: argparse.Namespace) -> int:
    """Score the vision model currently being served against the hand."""
    from .compare_vision import load_scoreboard, record, score_served_model, table

    if args.list:
        path = PROJECT_ROOT / "config" / "vision-models.yaml"
        print(path.read_text(encoding="utf-8"))
        return 0

    if args.table:
        print(table(load_scoreboard()))
        return 0

    cfg = (project().get("htr", {}) or {}).get("vlm", {}) or {}
    try:
        score = score_served_model(args.page, cfg, args.label)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (RuntimeError, OSError) as exc:
        print(f"the vision model did not answer: {exc}", file=sys.stderr)
        print("Start it first, for example:\n"
              f"  vllm serve {cfg.get('model', '<model>')} --dtype float16 "
              "--gpu-memory-utilization 0.85 --max-model-len 8192",
              file=sys.stderr)
        return 1

    print(f"{score.model}: {score.cer:.1%} of characters wrong over "
          f"{score.lines} lines in {score.seconds:.0f}s")
    if score.modernized:
        print(f"  modernized the writer's spelling of: {', '.join(score.modernized)}")
    print()
    print(table(record(score)))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Stage 0 through 8, in a browser, on the machine the book lives on."""
    from .server import serve

    host = "127.0.0.1" if args.local else args.host
    https_port = 0 if args.no_https else (
        int(args.https_port) if args.https_port else None)
    serve(host=host, port=int(args.port), https_port=https_port)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import compare, evaluate, write_scores
    from .holdout import resolve

    scores_path = Path(args.output or PROJECT_ROOT / "models" / "scores.json")
    root = data_root(args)
    verified_dir = Path(args.verified or root / "05_verified")
    held_out, reason = resolve(verified_dir.parent)
    if held_out:
        print(f"scoring held-out pages ({reason}): {', '.join(held_out)}\n")
    deltas = []
    result = evaluate(
        verified_dir,
        Path(args.consensus or root / "04_consensus"),
        Path(args.groundtruth or PROJECT_ROOT / "groundtruth"),
        holdout=held_out or None,
    )
    if result.scores:
        deltas = compare(result, scores_path)

    for score in result.scores:
        print(f"{score.page}: CER {score.cer:.2%}  WER {score.wer:.2%} "
              f"({score.characters} chars)")
    print(f"\n{result.summary()}")
    for line in deltas:
        print(f"    {line}")
    for warning in result.warnings:
        print(f"    ! {warning}")

    if result.scores:
        write_scores(result, scores_path)
    return 0




def cmd_fetch_models(args: argparse.Namespace) -> int:
    """Download the model weights, so a first run is not a blank book."""
    from .fetch import fetch_all

    state = {"last": -1}

    def on_progress(got: int, total: int) -> None:
        percent = int(got * 100 / total) if total else 0
        if percent >= state["last"] + 5:
            state["last"] = percent
            print(f"\r    {percent:3d}%  {got / 1e6:6.1f} / {total / 1e6:.1f} MB",
                  end="", flush=True)

    def on_message(text: str) -> None:
        print(f"\n  {text}" if state["last"] >= 0 else f"  {text}")
        state["last"] = -1

    print("Models")
    failures = fetch_all(on_progress=on_progress, on_message=on_message)
    if failures:
        print("\nCould not fetch:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    print("\nAll models present.")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check the machine against the configured profile, before a long run.

    Two questions, asked separately because they fail differently. Is this
    card big enough for these models, and are those models actually here.
    The second used not to be asked at all, which is how a machine with no
    weights and no vision server reported "No problems found".
    """
    from .hardware import check, format_readiness, format_report, readiness

    cfg = project()
    report = check(cfg)
    print(format_report(report))

    notes, problems = readiness(cfg)
    print(format_readiness(notes, problems))
    return 0 if (report.ok and not problems) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="historylator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="check this machine against the profile")
    p_doc.set_defaults(func=cmd_doctor)

    p_fetch = sub.add_parser("fetch-models", help="download the model weights")
    p_fetch.set_defaults(func=cmd_fetch_models)

    p_capture = sub.add_parser("capture", help="stage 0: check photographs before you stop shooting")
    p_capture.add_argument("-i", "--input", help="default data/00_raw")
    p_capture.set_defaults(func=cmd_capture)

    p_restore = sub.add_parser("restore", help="stage 1: clean camera originals")
    p_restore.add_argument("-i", "--input", help="default data/00_raw")
    p_restore.add_argument("-o", "--output", help="default data/01_normalized")
    p_restore.set_defaults(func=cmd_restore)

    p_layout = sub.add_parser("layout", help="stage 2: segment pages into lines")
    p_layout.add_argument("-i", "--input", help="default data/01_normalized")
    p_layout.add_argument("-o", "--output", help="default data/02_layout")
    p_layout.set_defaults(func=cmd_layout)


    p_htr = sub.add_parser("htr", help="stage 3: transcribe line crops with each engine")
    p_htr.add_argument("-i", "--input", help="default data/02_layout")
    p_htr.add_argument("-o", "--output", help="default data/03_htr")
    p_htr.add_argument("--force", action="store_true", help="re-run engines, ignoring the cache")
    p_htr.set_defaults(func=cmd_htr)

    p_adj = sub.add_parser("adjudicate", help="stage 4: decide what each line says")
    p_adj.add_argument("-i", "--input", help="default data/03_htr")
    p_adj.add_argument("-o", "--output", help="default data/04_consensus")
    p_adj.add_argument("--layout", help="default data/02_layout")
    p_adj.add_argument("--no-tiebreak", action="store_true", help="skip the remote engine")
    p_adj.set_defaults(func=cmd_adjudicate)

    p_ing = sub.add_parser("ingest", help="apply a review file and write verified text")
    p_ing.add_argument("answers", help="the JSON downloaded from the review tool")
    p_ing.add_argument("-o", "--output", help="default data/05_verified")
    p_ing.add_argument("--consensus", help="default data/04_consensus")
    p_ing.add_argument("--layout", help="default data/02_layout")
    p_ing.add_argument("--groundtruth", help="default groundtruth/")
    p_ing.add_argument("--force", action="store_true", help="overwrite verified text")
    p_ing.set_defaults(func=cmd_ingest)


    p_comp = sub.add_parser("compose", help="stage 7: verified lines -> paragraphs")
    p_comp.add_argument("-i", "--input", help="default data/05_verified")
    p_comp.add_argument("-o", "--output", help="default data/06_reading")
    p_comp.add_argument("--layout", help="default data/02_layout")
    p_comp.set_defaults(func=cmd_compose)

    p_tr = sub.add_parser("translate", help="stage 8: German -> raw Latvian")
    p_tr.add_argument("-i", "--input", help="default data/06_reading")
    p_tr.add_argument("-o", "--output", help="default data/07_translation")
    p_tr.add_argument("--no-verify", action="store_true",
                      help="skip the three-stage loop; draft only")
    p_tr.set_defaults(func=cmd_translate)

    p_serve = sub.add_parser("serve", help="open the web interface")
    p_serve.add_argument("--host", default="0.0.0.0",
                         help="0.0.0.0 (default) lets phones on this network "
                              "reach it; use --local to keep it on this machine")
    p_serve.add_argument("-p", "--port", default=8765,
                         help="the plain address, for the computer (default 8765)")
    p_serve.add_argument("--https-port", default=None,
                         help="the secure address, for phone cameras "
                              "(default: one above the plain port)")
    p_serve.add_argument("--no-https", action="store_true",
                         help="skip the secure address; phone cameras will not work")
    p_serve.add_argument("--local", action="store_true",
                         help="this machine only, nothing on the network")
    p_serve.set_defaults(func=cmd_serve)

    p_cv = sub.add_parser("compare-vision",
                          help="score the served vision model against the hand")
    p_cv.add_argument("-p", "--page", default="p0054",
                      help="a page with a hand transcription in groundtruth/")
    p_cv.add_argument("--label", default="",
                      help="name for the scoreboard; defaults to the configured model")
    p_cv.add_argument("--table", action="store_true",
                      help="print what has been measured so far and stop")
    p_cv.add_argument("--list", action="store_true",
                      help="print the models that exist and fit, and stop")
    p_cv.set_defaults(func=cmd_compare_vision)

    p_ev = sub.add_parser("evaluate", help="CER/WER against held-out pages only")
    p_ev.add_argument("-o", "--output", help="default models/scores.json")
    p_ev.add_argument("--verified", help="default data/05_verified")
    p_ev.add_argument("--consensus", help="default data/04_consensus")
    p_ev.add_argument("--groundtruth", help="default groundtruth/")
    p_ev.set_defaults(func=cmd_evaluate)

    p_review = sub.add_parser("review", help="stage 5: build the offline review file")
    p_review.add_argument("-i", "--input", help="default data/04_consensus")
    p_review.add_argument("-o", "--output", help="default review/queue.html")
    p_review.add_argument("--title", help="heading shown in the review file")
    p_review.add_argument("--key", help="storage key, usually the page id")
    p_review.set_defaults(func=cmd_review)

    # Every stage can be pointed at a book made through the website. Without
    # it they work on the repository's own data/, as they always have.
    for name, sub_parser in sub.choices.items():
        if name in ("serve", "doctor", "fetch-models"):
            continue
        sub_parser.add_argument(
            "--book", default=None,
            help="a book from the website, by its folder name under projects/")

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
