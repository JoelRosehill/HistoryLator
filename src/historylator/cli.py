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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="historylator")
    sub = parser.add_subparsers(dest="command", required=True)

    p_restore = sub.add_parser("restore", help="stage 1: clean camera originals")
    p_restore.add_argument("-i", "--input", help="default data/00_raw")
    p_restore.add_argument("-o", "--output", help="default data/01_normalized")
    p_restore.set_defaults(func=cmd_restore)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
