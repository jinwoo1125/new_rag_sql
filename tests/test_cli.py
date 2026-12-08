import io
from pathlib import Path

import duckdb
import pytest

from ragsql.backends import DuckDBBackend
from ragsql.cli import main, split_complete_statements, split_statements


def test_split_statements_ignores_semicolon_inside_quotes() -> None:
    sql = "SELECT * FROM docs WHERE title = 'a;b'; SHOW COLLECTIONS;"
    assert split_statements(sql) == [
        "SELECT * FROM docs WHERE title = 'a;b'",
        "SHOW COLLECTIONS",
    ]


def test_cli_command_and_demo_file(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)

    out = io.StringIO()
    err = io.StringIO()
    rc = main(["-f", "examples/demo.sql"], out=out, err=err)
    output = out.getvalue()
    assert rc == 0
    assert err.getvalue() == ""
    assert "Ingested" in output
    assert "company_docs" in output
    assert "EXPLAIN ANALYZE (optimizer=ON)" in output
    assert "Applied Rules:" in output
    assert "Citations:" in output
    assert "examples/sample_docs/hr_leave.md" in output
    # Ensure no local absolute home path leaks in CLI output
    assert "/Users/" not in output


def test_cli_repl_and_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)

    inp = io.StringIO("SHOW COLLECTIONS;\nSELECT * FROM missing;\n.exit\n")
    out = io.StringIO()
    err = io.StringIO()
    rc = main([], inp=inp, out=out, err=err)
    assert rc == 0
    assert "Interactive Shell" in out.getvalue()
    assert "Error:" in err.getvalue()


def test_split_statements_ignores_quotes_and_semicolons_in_comments() -> None:
    sql = "-- don't; panic\nSHOW COLLECTIONS; -- it's fine\nSELECT * FROM d WHERE t = 'a--b';"
    assert split_statements(sql) == [
        "SHOW COLLECTIONS",
        "SELECT * FROM d WHERE t = 'a--b'",
    ]


def test_repl_survives_backend_error_and_keeps_data(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise duckdb.ConversionException("simulated backend failure")

    monkeypatch.setattr(DuckDBBackend, "query", boom)
    inp = io.StringIO(
        "INGEST FROM 'examples/sample_docs/*.md' INTO kb;\n"
        "SELECT chunk_id FROM kb WHERE content SIMILAR TO 'x';\n"
        "SHOW COLLECTIONS;\n"
    )
    out = io.StringIO()
    err = io.StringIO()
    assert main([], inp=inp, out=out, err=err) == 0
    assert "Error:" in err.getvalue()
    assert "| kb         | 4      |" in out.getvalue()


def test_cli_ingest_outside_root_needs_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "work").mkdir()
    (tmp_path / "outside.md").write_text("outside", encoding="utf-8")
    monkeypatch.chdir(tmp_path / "work")
    cmd = "INGEST FROM '../outside.md' INTO kb"

    err = io.StringIO()
    assert main(["-c", cmd], out=io.StringIO(), err=err) == 1
    assert "outside the allowed root" in err.getvalue()
    out = io.StringIO()
    assert main(["--allow-outside-root", "-c", cmd], out=out, err=io.StringIO()) == 0
    assert "Ingested 1 chunk(s)" in out.getvalue()


def test_explain_rows_without_input_count_has_no_dangling_arrow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)
    out = io.StringIO()
    assert main(["-f", "examples/demo.sql"], out=out, err=io.StringIO()) == 0
    output = out.getvalue()
    assert "-->" not in output
    assert "[rows: 4 |" in output  # BackendRetrieval step: output count only


def test_cli_rejects_command_and_file_together(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["-c", "SHOW COLLECTIONS;", "-f", "examples/demo.sql"])
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "statements", "rest"),
    [
        ("SHOW COLLECTIONS", [], "SHOW COLLECTIONS"),
        ("SELECT * FROM d WHERE t = 'a;b", [], "SELECT * FROM d WHERE t = 'a;b"),
        ("SELECT * FROM d WHERE t = 'it''s;'", [], "SELECT * FROM d WHERE t = 'it''s;'"),
        ("SHOW COLLECTIONS -- later;\n", [], "SHOW COLLECTIONS -- later;\n"),
        (
            "SHOW COLLECTIONS; SELECT * FROM d WHERE t = 'x;",
            ["SHOW COLLECTIONS"],
            " SELECT * FROM d WHERE t = 'x;",
        ),
        ("SELECT * FROM d WHERE t = 'a;b';\n", ["SELECT * FROM d WHERE t = 'a;b'"], "\n"),
    ],
)
def test_split_complete_statements(text: str, statements: list[str], rest: str) -> None:
    assert split_complete_statements(text) == (statements, rest)


def test_repl_waits_for_semicolon_outside_quotes(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.chdir(repo_root)
    inp = io.StringIO(
        "INGEST FROM 'examples/sample_docs/*.md' INTO kb;\n"
        "SELECT chunk_id FROM kb\n"
        "WHERE content KEYWORD MATCH 'leave; policy\n"  # ';' inside an open quote
        "carry-over' LIMIT 1; SHOW\n"  # statement ends; 'SHOW' continues
        "COLLECTIONS;\n"
    )
    out = io.StringIO()
    err = io.StringIO()
    assert main([], inp=inp, out=out, err=err) == 0
    assert err.getvalue() == ""
    assert "chunk_id" in out.getvalue()
    assert "| kb         | 4      |" in out.getvalue()
