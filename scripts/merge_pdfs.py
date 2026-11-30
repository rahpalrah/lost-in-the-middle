#!/usr/bin/env python3
"""Merge every PDF in a folder (or a folder inside a .zip file) into one PDF.

    pip install pypdf
    python scripts/merge_pdfs.py FOLDER [-o merged.pdf] [--recursive] [--bookmarks]
    python scripts/merge_pdfs.py archive.zip/some/folder         # no need to extract the zip
    python scripts/merge_pdfs.py archive.zip --recursive          # every PDF in the zip

Files are merged in natural name order (file2.pdf before file10.pdf). Encrypted PDFs that open
with an empty password are included; others, and unreadable files, are skipped with a warning.
The output file is never merged into itself.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import BinaryIO

Source = tuple[str, Callable[[], BinaryIO]]


def natural_key(name: str) -> list[object]:
    """Sort key that orders file2.pdf before file10.pdf."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def split_zip_path(path: Path) -> tuple[Path, str] | None:
    """``C:/x/archive.zip/a/b`` -> (``C:/x/archive.zip``, ``a/b``); None if no .zip in the path."""
    parts = path.parts
    for i in range(len(parts), 0, -1):
        candidate = Path(*parts[:i])
        if candidate.suffix.lower() == ".zip" and candidate.is_file():
            return candidate, "/".join(parts[i:])
    return None


def folder_sources(folder: Path, recursive: bool, exclude: Path) -> list[Source]:
    """PDF files in a folder (optionally its subfolders), in natural order."""
    files = [
        p
        for p in folder.glob("**/*" if recursive else "*")
        if p.is_file() and p.suffix.lower() == ".pdf" and p.resolve() != exclude
    ]
    files.sort(key=lambda p: natural_key(str(p.relative_to(folder))))

    def opener(path: Path) -> Callable[[], BinaryIO]:
        return lambda: open(path, "rb")

    return [(str(p.relative_to(folder)), opener(p)) for p in files]


def zip_sources(archive: zipfile.ZipFile, inner: str, recursive: bool) -> list[Source]:
    """PDF members under ``inner`` inside a zip, read straight from the archive."""
    prefix = inner.strip("/")
    prefix = f"{prefix}/" if prefix else ""

    def wanted(name: str) -> bool:
        if name.endswith("/") or not name.lower().endswith(".pdf") or not name.startswith(prefix):
            return False
        return recursive or "/" not in name[len(prefix) :]

    names = sorted((n for n in archive.namelist() if wanted(n)), key=natural_key)

    def opener(member: str) -> Callable[[], BinaryIO]:
        return lambda: io.BytesIO(archive.read(member))

    return [(n[len(prefix) :], opener(n)) for n in names]


def main(argv: list[str] | None = None) -> int:
    """Merge the PDFs; returns a process exit code."""
    ap = argparse.ArgumentParser(description="Merge all PDFs in a folder or zip into one PDF.")
    ap.add_argument("source", type=Path, help="Folder, .zip file, or folder inside a .zip")
    ap.add_argument("-o", "--output", type=Path, help="Output file (default: next to the source)")
    ap.add_argument("-r", "--recursive", action="store_true", help="Include subfolders")
    ap.add_argument("--bookmarks", action="store_true", help="Add a bookmark per source file")
    args = ap.parse_args(argv)

    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        print("This script needs pypdf:  pip install pypdf", file=sys.stderr)
        return 1

    src: Path = args.source
    archive: zipfile.ZipFile | None = None
    if src.is_dir():
        output = (args.output or src / "merged.pdf").resolve()
        sources = folder_sources(src, args.recursive, output)
    else:
        found = split_zip_path(src)
        if found is None:
            print(f"Not a folder or a .zip file: {src}", file=sys.stderr)
            return 1
        zip_path, inner = found
        try:
            archive = zipfile.ZipFile(zip_path)
        except zipfile.BadZipFile:
            print(f"Not a valid zip file: {zip_path}", file=sys.stderr)
            return 1
        inner = inner.strip("/")
        if inner and not any(n.startswith(inner + "/") for n in archive.namelist()):
            print(f"No folder '{inner}' inside {zip_path.name}", file=sys.stderr)
            return 1
        label = "_".join([zip_path.stem, *PurePosixPath(inner).parts])
        output = (args.output or zip_path.parent / f"{label}_merged.pdf").resolve()
        sources = zip_sources(archive, inner, args.recursive)

    if not sources:
        hint = "" if args.recursive else " (add --recursive to include subfolders)"
        print(f"No PDF files in {src}{hint}", file=sys.stderr)
        return 1

    writer = PdfWriter()
    merged = skipped = 0
    for name, open_file in sources:
        try:
            reader = PdfReader(open_file())
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("password protected")
            start = len(writer.pages)
            for page in reader.pages:
                writer.add_page(page)
            if args.bookmarks:
                writer.add_outline_item(title=PurePosixPath(name).stem, page_number=start)
            merged += 1
            print(f"  + {name} ({len(reader.pages)} pages)")
        except Exception as exc:  # one bad file should not stop the merge
            skipped += 1
            print(f"  ! skipped {name}: {exc}", file=sys.stderr)

    if not merged:
        print("Nothing could be merged.", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as fh:
        writer.write(fh)
    if archive is not None:
        archive.close()
    print(
        f"Merged {merged} file(s), {len(writer.pages)} pages -> {output}"
        + (f"  ({skipped} skipped)" if skipped else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
