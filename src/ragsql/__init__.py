"""RAGSQL: RAG-native SQL query language and optimizer engine."""

from ragsql.engine import (
    AskResult,
    Citation,
    CollectionsResult,
    DropResult,
    Engine,
    ExplainResult,
    ExplainStep,
    IngestResult,
    QueryResult,
)
from ragsql.parser import ParseError, parse
from ragsql.planner import PlanError, build_plan

__version__ = "0.2.0"

__all__ = [
    "AskResult",
    "Citation",
    "CollectionsResult",
    "DropResult",
    "Engine",
    "ExplainResult",
    "ExplainStep",
    "IngestResult",
    "ParseError",
    "PlanError",
    "QueryResult",
    "__version__",
    "build_plan",
    "parse",
]
