"""Tests for the scoring logic in eval.py.

These cover the code that produces the exact-match and execution-match numbers
quoted in the README, so they run on CPU in seconds with no model download.
eval.py imports torch, datasets, transformers and peft at module level. None of
the logic under test touches them, so they are stubbed while eval.py is loaded
(always, so the result is the same whether or not they are installed) and the
real modules are put back afterwards.
"""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_HEAVY = ("torch", "datasets", "transformers", "peft")
_saved = {name: sys.modules.get(name) for name in _HEAVY}
for _name in _HEAVY:
    sys.modules[_name] = MagicMock()
try:
    _spec = importlib.util.spec_from_file_location(
        "nl2sql_eval", Path(__file__).resolve().parents[1] / "eval.py"
    )
    ev = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(ev)
finally:
    for _name, _module in _saved.items():
        if _module is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _module

SCHEMA = "CREATE TABLE t (a INT, b TEXT); INSERT INTO t VALUES (2, 'x'), (1, 'y'), (3, 'x');"


# --- clean_sql ---------------------------------------------------------------


def test_clean_sql_strips_markdown_fence():
    assert ev.clean_sql("```sql\nSELECT a FROM t;\n```") == "SELECT a FROM t"


def test_clean_sql_fence_is_case_insensitive():
    assert ev.clean_sql("```SQL\nSELECT a FROM t\n```") == "SELECT a FROM t"


def test_clean_sql_keeps_only_first_statement():
    assert ev.clean_sql("SELECT a FROM t; SELECT b FROM t") == "SELECT a FROM t"


def test_clean_sql_trims_whitespace():
    assert ev.clean_sql("   SELECT a FROM t   ") == "SELECT a FROM t"


def test_clean_sql_empty_input():
    assert ev.clean_sql("") == ""


# --- normalize ---------------------------------------------------------------


def test_normalize_ignores_case_whitespace_and_trailing_semicolon():
    assert ev.normalize("SELECT  a\nFROM   t;") == "select a from t"


def test_normalize_still_tells_different_queries_apart():
    assert ev.normalize("SELECT a FROM t") != ev.normalize("SELECT b FROM t")


# --- exec_result -------------------------------------------------------------


def test_exec_result_ignores_row_order():
    asc = ev.exec_result(SCHEMA, "SELECT a FROM t ORDER BY a ASC")
    desc = ev.exec_result(SCHEMA, "SELECT a FROM t ORDER BY a DESC")
    assert asc == desc == ["(1,)", "(2,)", "(3,)"]


def test_exec_result_different_queries_can_match():
    assert ev.exec_result(SCHEMA, "SELECT a FROM t WHERE b = 'x'") == ev.exec_result(
        SCHEMA, "SELECT a FROM t WHERE a != 1"
    )


def test_exec_result_different_results_differ():
    assert ev.exec_result(SCHEMA, "SELECT a FROM t") != ev.exec_result(
        SCHEMA, "SELECT a FROM t WHERE a > 1"
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELEC a FROM t",  # syntax error
        "SELECT a FROM missing_table",  # unknown table
        "SELECT nope FROM t",  # unknown column
    ],
)
def test_exec_result_returns_none_when_query_cannot_run(query):
    assert ev.exec_result(SCHEMA, query) is None


def test_exec_result_returns_none_for_broken_schema():
    assert ev.exec_result("CREATE TABLE (", "SELECT 1") is None


def test_exec_result_does_not_leak_state_between_calls():
    ev.exec_result("CREATE TABLE only_here (x INT);", "SELECT x FROM only_here")
    assert ev.exec_result(SCHEMA, "SELECT x FROM only_here") is None


# --- build_prompt ------------------------------------------------------------


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "PROMPT"


def test_build_prompt_message_layout():
    tok = FakeTokenizer()
    assert ev.build_prompt(tok, "CREATE TABLE t (a INT);", "How many rows?") == "PROMPT"
    messages, kwargs = tok.calls[0]
    assert messages[0] == {"role": "system", "content": ev.SYSTEM_PROMPT}
    assert messages[1] == {
        "role": "user",
        "content": "Schema:\nCREATE TABLE t (a INT);\n\nQuestion: How many rows?",
    }
    assert kwargs == {"tokenize": False, "add_generation_prompt": True}


# --- evaluate ----------------------------------------------------------------


def _row(question, gold, schema=SCHEMA):
    return {"sql_context": schema, "sql_prompt": question, "sql": gold}


def _evaluate(monkeypatch, rows, predictions):
    """Run evaluate() with generate() replaced by canned predictions."""
    by_question = dict(predictions)
    monkeypatch.setattr(
        ev, "generate", lambda model, tok, schema, question: by_question[question]
    )
    return ev.evaluate(None, None, rows, "TEST")


def test_evaluate_scores_exact_and_execution_separately(monkeypatch):
    rows = [
        _row("same", "SELECT a FROM t"),
        _row("reworded", "SELECT a FROM t WHERE b = 'x'"),
        _row("wrong", "SELECT a FROM t"),
        # Gold query cannot run, so this row is left out of execution-match.
        _row("unrunnable", "SELECT z FROM t"),
    ]
    predictions = {
        "same": "select  a from t;",  # exact (after normalising) and execution match
        "reworded": "SELECT a FROM t WHERE a != 1",  # same rows, different text
        "wrong": "SELECT a FROM t WHERE a > 2",  # different rows
        "unrunnable": "SELECT a FROM t",
    }
    exact, execm = _evaluate(monkeypatch, rows, predictions)
    assert exact == pytest.approx(25.0)  # 1 of 4
    assert execm == pytest.approx(200 / 3)  # 2 of the 3 rows whose gold runs


def test_evaluate_unrunnable_prediction_is_a_miss(monkeypatch):
    rows = [_row("q", "SELECT a FROM t")]
    exact, execm = _evaluate(monkeypatch, rows, {"q": "SELEC a FROM t"})
    assert (exact, execm) == (0, 0)


def test_evaluate_perfect_score(monkeypatch):
    rows = [_row("q1", "SELECT a FROM t"), _row("q2", "SELECT b FROM t")]
    exact, execm = _evaluate(
        monkeypatch, rows, {"q1": "SELECT a FROM t", "q2": "SELECT b FROM t"}
    )
    assert (exact, execm) == (100, 100)


def test_evaluate_empty_set_does_not_divide_by_zero(monkeypatch):
    assert _evaluate(monkeypatch, [], {}) == (0, 0)
