#!/usr/bin/env python3
"""Merge every PDF in a folder into one PDF.

    pip install pypdf
    python scripts/merge_pdfs.py FOLDER [-o merged.pdf] [--recursive] [--bookmarks]

Files are merged in natural name order (file2.pdf before file10.pdf). Encrypted PDFs that open
with an empty password are included; others, and unreadable files, are skipped with a warning.
The output file is never merged into itself.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def natural_key(path: Path) -> list[object]:
    """Sort key that orders file2.pdf before file10.pdf."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def main(argv: list[str] | None = None) -> int:
    """Merge the PDFs; returns a process exit code."""
    ap = argparse.ArgumentParser(description="Merge all PDFs in a folder into one PDF.")
    ap.add_argument("folder", type=Path, help="Folder containing the PDF files")
    ap.add_argument("-o", "--output", type=Path, help="Output file (default: FOLDER/merged.pdf)")
    ap.add_argument("-r", "--recursive", action="store_true", help="Include subfolders")
    ap.add_argument("--bookmarks", action="store_true", help="Add a bookmark per source file")
    args = ap.parse_args(argv)

    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        print("This script needs pypdf:  pip install pypdf", file=sys.stderr)
        return 1

    folder = args.folder
    if not folder.is_dir():
        print(f"Not a folder: {folder}", file=sys.stderr)
        return 1
    output = (args.output or folder / "merged.pdf").resolve()
    pattern = "**/*" if args.recursive else "*"
    files = sorted(
        (
            p
            for p in folder.glob(pattern)
            if p.is_file() and p.suffix.lower() == ".pdf" and p.resolve() != output
        ),
        key=natural_key,
    )
    if not files:
        print(f"No PDF files in {folder}", file=sys.stderr)
        return 1

    writer = PdfWriter()
    merged = skipped = 0
    for path in files:
        try:
            reader = PdfReader(path)
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("password protected")
            start = len(writer.pages)
            for page in reader.pages:
                writer.add_page(page)
            if args.bookmarks:
                writer.add_outline_item(title=path.stem, page_number=start)
            merged += 1
            print(f"  + {path.name} ({len(reader.pages)} pages)")
        except Exception as exc:  # one bad file should not stop the merge
            skipped += 1
            print(f"  ! skipped {path.name}: {exc}", file=sys.stderr)

    if not merged:
        print("Nothing could be merged.", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as fh:
        writer.write(fh)
    print(
        f"Merged {merged} file(s), {len(writer.pages)} pages -> {output}"
        + (f"  ({skipped} skipped)" if skipped else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
