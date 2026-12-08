"""CLI/REPL parsing, error handling and LLM response guards (#35)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from ragsql import parse
from ragsql.cli import main, split_complete_statements, split_statements
from ragsql.providers import openai_compat

REPO = Path(__file__).resolve().parent.parent


# 1. backslash escapes -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            r"SELECT * FROM d WHERE t = 'don\'t; stop'; SHOW COLLECTIONS;",
            [r"SELECT * FROM d WHERE t = 'don\'t; stop'", "SHOW COLLECTIONS"],
        ),
        (
            r"SELECT * FROM d WHERE t = 'a\\'; SHOW COLLECTIONS",
            [r"SELECT * FROM d WHERE t = 'a\\'", "SHOW COLLECTIONS"],
        ),
        (
            "SELECT * FROM d WHERE t = 'it''s; ok'; SHOW COLLECTIONS",
            ["SELECT * FROM d WHERE t = 'it''s; ok'", "SHOW COLLECTIONS"],
        ),
        (
            r"SELECT * FROM d WHERE t = 'C:\docs'; SHOW COLLECTIONS",
            [r"SELECT * FROM d WHERE t = 'C:\docs'", "SHOW COLLECTIONS"],
        ),
    ],
)
def test_splitters_follow_the_grammar_escapes(script: str, expected: list[str]) -> None:
    assert split_statements(script) == expected
    complete, rest = split_complete_statements(script + ";")
    assert complete == expected
    assert rest == ""
    for stmt in expected:  # every piece is a statement the parser accepts
        parse(stmt)


def test_split_complete_waits_inside_an_escaped_quote() -> None:
    assert split_complete_statements(r"SELECT * FROM d WHERE t = 'don\'t;") == (
        [],
        r"SELECT * FROM d WHERE t = 'don\'t;",
    )


@pytest.mark.parametrize(
    ("literal", "value"),
    [
        (r"'a\\b'", "a\\b"),
        (r"'it\'s'", "it's"),
        ("'it''s'", "it's"),
        (r"'x\\\'y'", "x\\'y"),
        (r"'C:\docs\*.md'", r"C:\docs\*.md"),  # other backslashes stay as typed
        (r"'\d+'", r"\d+"),
        (r"'end\\'", "end\\"),
    ],
)
def test_string_literal_unescaping(literal: str, value: str) -> None:
    stmt = parse(f"SELECT chunk_id FROM d WHERE content KEYWORD MATCH {literal}")
    assert stmt.where.query == value  # type: ignore[union-attr]


# 2. REPL and comments -------------------------------------------------------------------


class _TTY(io.StringIO):
    def isatty(self) -> bool:
        return True


def _repl(text: str) -> tuple[str, str]:
    out, err = io.StringIO(), io.StringIO()
    assert main([], inp=_TTY(text), out=out, err=err) == 0
    return out.getvalue(), err.getvalue()


def test_comment_only_line_does_not_enter_continuation() -> None:
    out, err = _repl("-- just a note\n.exit\nSHOW COLLECTIONS;\n")
    assert "   ...> " not in out
    assert "(0 rows)" not in out  # .exit was honored before SHOW COLLECTIONS
    assert err == ""


@pytest.mark.parametrize("exit_cmd", ["quit", ".exit"])
def test_trailing_comment_does_not_swallow_exit(exit_cmd: str) -> None:
    out, err = _repl(f"SHOW COLLECTIONS; -- done\n{exit_cmd}\nSHOW COLLECTIONS;\n")
    assert out.count("(0 rows)") == 1
    assert "   ...> " not in out
    assert err == ""


def test_comment_inside_a_multiline_statement_still_continues() -> None:
    out, err = _repl("SHOW\n-- still typing\nCOLLECTIONS;\n")
    assert "   ...> " in out
    assert "(0 rows)" in out
    assert err == ""


# 3. CLI arguments -----------------------------------------------------------------------


def test_missing_script_file_is_reported_not_raised(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    assert main(["-f", str(tmp_path / "missing.sql")], out=out, err=err) == 1
    assert err.getvalue().startswith("Error: ")
    assert "missing.sql" in err.getvalue()


def test_non_utf8_script_file_is_reported(tmp_path: Path) -> None:
    bad = tmp_path / "bad.sql"
    bad.write_bytes(b"SHOW COLLECTIONS; \xff\xfe")
    err = io.StringIO()
    assert main(["-f", str(bad)], out=io.StringIO(), err=err) == 1
    assert err.getvalue().startswith("Error: ")


@pytest.mark.parametrize("flag", ["--embed-model", "--llm-model"])
def test_model_flags_need_a_real_provider(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([flag, "x", "-c", "SHOW COLLECTIONS;"])
    assert exc.value.code == 2
    assert "need --provider ollama or openai" in capsys.readouterr().err


def test_model_flags_are_accepted_with_a_real_provider() -> None:
    out = io.StringIO()
    rc = main(
        [
            "--provider",
            "ollama",
            "--embed-model",
            "e",
            "--llm-model",
            "l",
            "-c",
            "SHOW COLLECTIONS;",
        ],
        out=out,
        err=io.StringIO(),
    )
    assert rc == 0
    assert "(0 rows)" in out.getvalue()


# 4. LLM response guards -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ({"choices": []}, "has no choices"),
        ({}, "has no choices"),
        ({"choices": [{"message": {"content": None}}]}, "has no text content"),
        ({"choices": [{"message": None}]}, "has no text content"),
        ({"choices": ["oops"]}, "has no text content"),
    ],
)
def test_llm_rejects_malformed_responses(
    monkeypatch: pytest.MonkeyPatch, response: dict[str, Any], message: str
) -> None:
    monkeypatch.setattr(openai_compat, "_post_json", lambda *a, **k: response)
    llm = openai_compat.OpenAICompatLLMProvider(base_url="http://127.0.0.1:9/v1", api_key="")
    with pytest.raises(ValueError, match=message):
        llm.generate("q", ["ctx"])


def test_llm_returns_stripped_text(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = {"choices": [{"message": {"content": "  answer \n"}}]}
    monkeypatch.setattr(openai_compat, "_post_json", lambda *a, **k: resp)
    llm = openai_compat.OpenAICompatLLMProvider(base_url="http://127.0.0.1:9/v1", api_key="")
    assert llm.generate("q", ["ctx"]) == "answer"


def test_ask_with_an_empty_llm_response_is_an_error_line(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        if url.endswith("/embeddings"):
            return {
                "data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(body["input"]))]
            }
        return {"choices": []}

    monkeypatch.setattr(openai_compat, "_post_json", fake_post)
    monkeypatch.chdir(REPO)
    out, err = io.StringIO(), io.StringIO()
    script = (
        "INGEST FROM 'examples/sample_docs/*.md' INTO kb;"
        "ASK '연차는?' WITH CONTEXT (SELECT * FROM kb WHERE content SIMILAR TO '연차' LIMIT 2);"
    )
    assert main(["--provider", "ollama", "-c", script], out=out, err=err) == 1
    assert "has no choices" in err.getvalue()
