from importlib.metadata import version

import duckdb
import lark

import ragsql


def test_package_imports_and_version() -> None:
    assert ragsql.__version__ == version("ragsql")
    assert hasattr(lark, "Lark")
    assert duckdb.connect(":memory:").execute("SELECT 1").fetchone() == (1,)
