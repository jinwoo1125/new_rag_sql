import sys
from pathlib import Path

import pytest

from ragsql import Engine
from ragsql.chunker import chunk_code, html_to_text, jsonl_records, load_and_chunk


def _minimal_pdf(text: str) -> bytes:
    """A one-page PDF with `text` (ASCII) in Helvetica, with a correct xref table."""
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 144] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_html_to_text_drops_scripts_and_keeps_blocks() -> None:
    html = """<html><head><title>T</title><style>p{color:red}</style></head>
    <body><h1>Leave   policy</h1><script>alert('x')</script>
    <p>Carry over up to <b>5 days</b>.</p>
    <ul><li>One</li><li>Two &amp; three</li></ul></body></html>"""
    assert html_to_text(html) == ("Leave policy\n\nCarry over up to 5 days.\n\nOne\n\nTwo & three")


def test_jsonl_records_fields_fallback_and_errors() -> None:
    text = '{"text": "a"}\n\n{"content": "b", "id": 2}\n{"title": "c"}\n"plain"\n'
    assert jsonl_records(text, "x.jsonl") == ["a", "b", '{"title": "c"}', "plain"]
    with pytest.raises(ValueError, match=r"x.jsonl: line 2 is not valid JSON"):
        jsonl_records('{"text": "a"}\n{oops\n', "x.jsonl")


def test_chunk_code_keeps_top_level_blocks_whole() -> None:
    funcs = [
        "@decorator\ndef first(a):\n    x = a + 1\n\n    return x",
        "def second(b):\n    return b * 2",
        "class Third:\n    def method(self):\n        return 3",
    ]
    source = "\n\n\n".join(funcs) + "\n"
    # Blocks are 52, 31 and 51 chars: the first two fit in 90 together, the third does not.
    chunks = chunk_code(source, size=90, overlap=10)
    # Blocks stay whole (the blank line inside first() is not a boundary).
    assert chunks == [f"{funcs[0]}\n\n{funcs[1]}", funcs[2]]
    # An oversized block falls back to the sliding-window chunker.
    long_func = "def big():\n" + "\n".join(f"    v{i} = {i}" for i in range(40))
    assert all(len(c) <= 80 for c in chunk_code(long_func, size=80, overlap=10))
    assert chunk_code("\n\n", size=50, overlap=5) == []


def test_ingest_mixed_formats(tmp_path: Path) -> None:
    (tmp_path / "page.html").write_text(
        "<p>Remote work twice a week.</p><script>var secret = 1;</script>", encoding="utf-8"
    )
    (tmp_path / "faq.jsonl").write_text(
        '{"text": "Vacation carry over max 5 days."}\n{"text": "Expense limit 50000 won."}\n',
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text("def a():\n    return 1\n\n\ndef b():\n    return 2\n")
    (tmp_path / "doc.pdf").write_bytes(_minimal_pdf("Security badge required"))

    files, chunks = load_and_chunk("*", size=500, overlap=50, base_dir=tmp_path)
    by_source = {}
    for c in chunks:
        by_source.setdefault(c.source, []).append(c.content)
    assert files == 4
    assert by_source["page.html"] == ["Remote work twice a week."]
    # Two short records stay two chunks: no chunk mixes records.
    assert by_source["faq.jsonl"] == ["Vacation carry over max 5 days.", "Expense limit 50000 won."]
    assert by_source["app.py"] == ["def a():\n    return 1\n\ndef b():\n    return 2"]
    assert by_source["doc.pdf"] == ["Security badge required"]

    engine = Engine(base_dir=tmp_path)
    engine.execute("INGEST FROM '*' INTO kb")
    res = engine.execute("SELECT source FROM kb WHERE content KEYWORD MATCH 'badge' LIMIT 1")
    assert res.rows[0]["source"] == "doc.pdf"


def test_pdf_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="Cannot read PDF 'bad.pdf'"):
        load_and_chunk("bad.pdf", base_dir=tmp_path)

    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(RuntimeError, match=r"ragsql\[pdf\]"):
        load_and_chunk("bad.pdf", base_dir=tmp_path)
