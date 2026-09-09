"""Command line entry points, one per pipeline stage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from .config import DATA_DIR, PROJECT_ROOT, project
from .restore import restore_page


def cmd_restore(args: argparse.Namespace) -> int:
    src_dir = Path(args.input or DATA_DIR / "00_raw")
    out_dir = Path(args.output or DATA_DIR / "01_normalized")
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

    src_dir = Path(args.input or DATA_DIR / "01_normalized")
    out_dir = Path(args.output or DATA_DIR / "02_layout")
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

    source = Path(args.input or DATA_DIR / "04_consensus")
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

    src = Path(args.input or DATA_DIR / "00_raw")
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

    layout_dir = Path(args.input or DATA_DIR / "02_layout")
    htr_dir = Path(args.output or DATA_DIR / "03_htr")
    manifests = find_manifests(layout_dir)
    if not manifests:
        print(f"no segmented pages in {layout_dir}; run `make layout` first", file=sys.stderr)
        return 1

    cfg = project().get("htr", {})
    order = list(cfg.get("engines", ["kraken", "vlm"]))
    print(f"engines: {' -> '.join(order)} (loaded one at a time)")

    failures = 0
    for manifest in manifests:
        readings = transcribe_page(manifest, htr_dir, order, cfg, force=args.force)
        got = {name: len(lines) for name, lines in readings.readings.items()}
        print(f"{readings.page}: {got}")
        for error in readings.errors[:5]:
            print(f"    ! {error}")
        failures += len(readings.errors)

    print(f"\n{len(manifests)} page(s) transcribed -> {htr_dir}")
    if failures:
        print(f"{failures} engine error(s); adjudication will use what succeeded.")
    return 0


def cmd_adjudicate(args: argparse.Namespace) -> int:
    from .transcribe import adjudicate_page, estimate_cost, find_manifests

    layout_dir = Path(args.layout or DATA_DIR / "02_layout")
    htr_dir = Path(args.input or DATA_DIR / "03_htr")
    out_dir = Path(args.output or DATA_DIR / "04_consensus")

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
    from .ingest import count_groundtruth, ingest_review

    answers = Path(args.answers)
    if not answers.exists():
        print(f"no such review file: {answers}", file=sys.stderr)
        return 1

    groundtruth = Path(args.groundtruth or PROJECT_ROOT / "groundtruth")
    try:
        result = ingest_review(
            answers,
            Path(args.consensus or DATA_DIR / "04_consensus"),
            Path(args.output or DATA_DIR / "05_verified"),
            groundtruth,
            Path(args.layout or DATA_DIR / "02_layout"),
            force=args.force,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="historylator")
    sub = parser.add_subparsers(dest="command", required=True)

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

    p_review = sub.add_parser("review", help="stage 5: build the offline review file")
    p_review.add_argument("-i", "--input", help="default data/04_consensus")
    p_review.add_argument("-o", "--output", help="default review/queue.html")
    p_review.add_argument("--title", help="heading shown in the review file")
    p_review.add_argument("--key", help="storage key, usually the page id")
    p_review.set_defaults(func=cmd_review)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
