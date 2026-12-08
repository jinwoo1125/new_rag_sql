"""Document loaders (text, Markdown, HTML, JSONL, PDF, source code) and chunkers."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    index: int


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks, preferring natural whitespace boundaries."""
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < size, got {overlap}")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + size, length)
        if end < length:
            # Prefer breaking on paragraph or whitespace in the second half of the window
            min_break = start + max(size // 2, 1)
            cut = cleaned.rfind("\n\n", min_break, end)
            if cut == -1:
                cut = cleaned.rfind("\n", min_break, end)
            if cut == -1:
                cut = cleaned.rfind(" ", min_break, end)
            if cut > start:
                end = cut

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start
    return chunks


CODE_SUFFIXES = frozenset(
    (
        ".py .js .jsx .ts .tsx .go .rs .java .kt .c .h .cc .cpp .hpp .cs .rb .php .swift .scala .sh"
    ).split()
)


def _top_level_blocks(text: str) -> list[str]:
    """Split source code where a blank line is followed by an unindented line.

    That boundary starts a new top-level definition in most languages (def/class/func/...),
    keeping decorators and doc comments with what follows them.
    """
    blocks: list[list[str]] = [[]]
    prev_blank = False
    for line in text.splitlines():
        if prev_blank and line[:1] not in ("", " ", "\t") and blocks[-1]:
            blocks.append([])
        blocks[-1].append(line)
        prev_blank = not line.strip()
    return [b for b in ("\n".join(lines).strip() for lines in blocks) if b]


def chunk_code(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Pack whole top-level blocks into chunks of at most `size` characters.

    A block longer than `size` falls back to `chunk_text` (with `overlap`).
    """
    chunks: list[str] = []
    buf = ""
    for block in _top_level_blocks(text):
        if len(block) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(chunk_text(block, size=size, overlap=overlap))
        elif not buf:
            buf = block
        elif len(buf) + 2 + len(block) <= size:
            buf = f"{buf}\n\n{block}"
        else:
            chunks.append(buf)
            buf = block
    if buf:
        chunks.append(buf)
    return chunks


class _HTMLText(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "head"})
    _BLOCK = frozenset(
        "p div br li tr h1 h2 h3 h4 h5 h6 section article header footer pre blockquote "
        "table ul ol dt dd title".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(self._skip - 1, 0)
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Visible text of an HTML document, one block element per line."""
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(parser.parts).splitlines())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def jsonl_records(text: str, name: str) -> list[str]:
    """One text per JSONL record: its "text" or "content" string field, else the whole record."""
    records: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}: line {lineno} is not valid JSON ({exc.msg})") from exc
        field = rec
        if isinstance(rec, dict):
            # A null or non-string "text" falls back to "content" (not the whole record).
            text_field = rec.get("text")
            field = text_field if isinstance(text_field, str) else rec.get("content")
        records.append(field if isinstance(field, str) else json.dumps(rec, ensure_ascii=False))
    return records


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PDF ingest requires the 'pdf' extra: pip install 'ragsql[pdf]'"
        ) from exc
    try:
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    except Exception as exc:  # pypdf raises many error types for malformed files
        raise ValueError(f"Cannot read PDF {path.name!r}: {exc}") from exc


def _load_pieces(path: Path, size: int, overlap: int) -> list[str]:
    """Extract a file's text by its suffix and chunk it; unknown suffixes are read as UTF-8."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return chunk_text(_pdf_text(path), size=size, overlap=overlap)
    text = path.read_text(encoding="utf-8")
    if suffix in (".html", ".htm"):
        return chunk_text(html_to_text(text), size=size, overlap=overlap)
    if suffix == ".jsonl":
        # Chunk each record on its own so no chunk mixes two records.
        return [
            piece
            for record in jsonl_records(text, path.name)
            for piece in chunk_text(record, size=size, overlap=overlap)
        ]
    if suffix in CODE_SUFFIXES:
        return chunk_code(text, size=size, overlap=overlap)
    return chunk_text(text, size=size, overlap=overlap)


def load_and_chunk(
    pattern: str,
    *,
    size: int = 500,
    overlap: int = 50,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    max_file_bytes: int = 10 * 1024 * 1024,
) -> tuple[int, list[TextChunk]]:
    """Load files matching a glob pattern and split them into deterministic chunks.

    Returns the number of matched files and the chunks; see `load_documents`.
    """
    doc_ids, chunks = load_documents(
        pattern,
        size=size,
        overlap=overlap,
        base_dir=base_dir,
        allow_outside_root=allow_outside_root,
        max_file_bytes=max_file_bytes,
    )
    return len(doc_ids), chunks


def load_documents(
    pattern: str,
    *,
    size: int = 500,
    overlap: int = 50,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    max_file_bytes: int = 10 * 1024 * 1024,
) -> tuple[list[str], list[TextChunk]]:
    """Like `load_and_chunk`, but returns the doc_id of every matched file.

    A file that yields no chunks (empty or whitespace-only) still has its doc_id listed, so
    re-ingesting it can delete the chunks it had before.

    Unless `allow_outside_root` is set, every file must resolve (symlinks included) inside
    `base_dir` (default: the working directory).
    """
    root = (base_dir or Path.cwd()).resolve()
    search_pattern = pattern if Path(pattern).is_absolute() else str(root / pattern)
    # Reject absolute / `..` escapes before globbing, so e.g. '/**/*' never walks the filesystem.
    if not allow_outside_root and not Path(os.path.normpath(search_pattern)).is_relative_to(root):
        raise ValueError(f"Path {pattern!r} is outside the allowed root directory")
    matched = sorted(p for p in glob.glob(search_pattern, recursive=True) if Path(p).is_file())
    if not matched:
        raise FileNotFoundError(f"No files matched pattern: {pattern!r}")

    doc_ids: list[str] = []
    chunks: list[TextChunk] = []
    for raw_path in matched:
        path = Path(raw_path).resolve()
        if not allow_outside_root and not path.is_relative_to(root):
            raise ValueError(f"Path {pattern!r} resolves outside the allowed root directory")
        if path.stat().st_size > max_file_bytes:
            raise ValueError(
                f"File {path.name!r} exceeds the {max_file_bytes}-byte ingest size limit"
            )
        try:
            display_source = path.relative_to(root).as_posix()
            doc_key = display_source  # root-relative: unique, and stable if the root moves
        except ValueError:
            # Outside root only the file name is shown (no local absolute path is stored),
            # but the id hashes the full path so a/readme.md and b/readme.md don't collide.
            display_source = path.name
            doc_key = path.as_posix()

        doc_id = hashlib.sha256(doc_key.encode("utf-8")).hexdigest()[:12]
        doc_ids.append(doc_id)
        pieces = _load_pieces(path, size, overlap)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{doc_id}_{idx:04d}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source=display_source,
                    content=piece,
                    index=idx,
                )
            )
    return doc_ids, chunks
