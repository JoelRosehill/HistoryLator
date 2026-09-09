"""Command line entry points, one per pipeline stage."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from .config import DATA_DIR, project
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="historylator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_restore = sub.add_parser("restore", help="stage 1: clean camera originals")
    p_restore.add_argument("-i", "--input", help="default data/00_raw")
    p_restore.add_argument("-o", "--output", help="default data/01_normalized")
    p_restore.set_defaults(func=cmd_restore)

    p_layout = sub.add_parser("layout", help="stage 2: segment pages into lines")
    p_layout.add_argument("-i", "--input", help="default data/01_normalized")
    p_layout.add_argument("-o", "--output", help="default data/02_layout")
    p_layout.set_defaults(func=cmd_layout)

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
