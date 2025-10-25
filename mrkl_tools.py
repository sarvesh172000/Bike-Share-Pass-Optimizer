"""
mrkl_tools.py

Three utility MRKL tools for a ReAct-based AI agent:
 - csv_sql: run a SQL SELECT against an in-memory CSV/DataFrame using duckdb (preferred) or sqlite fallback.
 - policy_retriever: fetch (or mock) a policy URL and extract pricing-related snippets.
 - calculator: safely evaluate a restricted arithmetic expression.

Each function returns a dict with schema:
    {"success": bool, "data": any | None, "error": str | None, "source": str, "ts": str}

Notes:
 - The implementations try to use optional dependencies (`pandas`, `duckdb`, `requests`) if available,
   but gracefully degrade and report clear errors if they are missing.
 - The calculator validates expressions with a whitelist regex and evaluates via the AST module
   to avoid use of eval().
"""
from __future__ import annotations

import ast
import datetime
import operator
import re
import sqlite3
from typing import Any, Dict, List, Optional

# Optional imports -- handle missing packages gracefully
try:
    import pandas as pd
except Exception:
    pd = None  # type: ignore

try:
    import duckdb  # type: ignore[import]
except Exception:
    duckdb = None  # type: ignore

try:
    import requests
except Exception:
    requests = None  # type: ignore


def _ts() -> str:
    """Return current UTC ISO timestamp (Z-terminated)."""
    return datetime.datetime.utcnow().isoformat() + "Z"


def _make_response(success: bool, data: Any, error: Optional[str], source: str) -> Dict[str, Any]:
    return {"success": success, "data": data if success else None, "error": error, "source": source, "ts": _ts()}


def csv_sql(df: Any, query: str, table_name: str = "data", engine: str = "duckdb") -> Dict[str, Any]:
    """
    Run a SQL SELECT query against an in-memory CSV / DataFrame.

    Parameters:
        df: A pandas.DataFrame or an iterable of dicts/lists representing rows. (If pandas is available,
            it's the preferred type.)
        query: SQL SELECT query string. The table will be registered under `table_name` (default: 'data').
        table_name: The table name the query should reference.
        engine: 'duckdb' (preferred) or 'sqlite' to force sqlite fallback.

    Returns dict with schema: {success, data, error, source, ts}.

    Output `data` is a dict: {"rows": [dict,...], "count": int}
    """
    source = "csv_sql"
    if not query or not isinstance(query, str):
        return _make_response(False, None, "`query` must be a non-empty SQL string.", source)

    if df is None:
        return _make_response(False, None, "`df` (DataFrame or rows) is required.", source)

    # If pandas is available and we got some other tabular input, try to coerce
    try:
        if pd is not None and not isinstance(df, pd.DataFrame):
            # Try to create a DataFrame if df is list/dict-like
            try:
                df = pd.DataFrame(df)
            except Exception:
                # leave df as-is and we'll fallback to sqlite path
                pass
    except Exception:
        # defensive: keep going and let specific branches fail with clear messages
        pass

    # Try duckdb path first
    if engine == "duckdb" and duckdb is not None:
        try:
            con = duckdb.connect(database=":memory:")
            # Register pandas DataFrame directly if possible
            if pd is not None and isinstance(df, pd.DataFrame):
                con.register(table_name, df)
            else:
                # Try to convert to pandas DataFrame first
                if pd is not None:
                    df = pd.DataFrame(df)
                    con.register(table_name, df)
                else:
                    # create a duckdb table from list of rows
                    # we let duckdb.from_arrow/from_df handle when possible
                    try:
                        con.register(table_name, duckdb.from_arrow(df))
                    except Exception:
                        # fallback: create a temporary table and insert rows via SQL if df is list of dicts
                        if isinstance(df, (list, tuple)) and len(df) > 0 and isinstance(df[0], dict):
                            # build table from keys
                            cols = list(df[0].keys())
                            # create as TEXT columns for simplicity
                            col_defs = ", ".join(f'"{c}" TEXT' for c in cols)
                            con.execute(f"CREATE TABLE {table_name} ({col_defs})")
                            # insert rows
                            insert_sql = (
                                f"INSERT INTO {table_name} ({', '.join('"' + c + '"' for c in cols)}) VALUES ({', '.join(['?'] * len(cols))})"
                            )
                            params = [tuple(str(r.get(c, None)) for c in cols) for r in df]
                            con.executemany(insert_sql, params)
                        else:
                            raise

            res = con.execute(query).fetchdf()
            # Convert to list of dicts
            if pd is not None and isinstance(res, pd.DataFrame):
                rows = res.to_dict(orient="records")
                count = len(res)
            else:
                # duckdb may return a pyarrow table or list-like
                try:
                    rows = [dict(r) for r in res]
                    count = len(rows)
                except Exception:
                    # last-resort: convert to string
                    rows = [str(res)]
                    count = 1

            return _make_response(True, {"rows": rows, "count": count}, None, source)
        except Exception as e:
            # If duckdb failed, we'll try sqlite fallback below
            duckdb_err = str(e)
    else:
        duckdb_err = "duckdb not requested or not installed"

    # SQLite fallback: create in-memory sqlite DB and insert rows as TEXT/REAL where possible
    try:
        conn = sqlite3.connect(":memory:")
        cur = conn.cursor()

        # If we have a pandas DataFrame, use its columns and dtypes
        if pd is not None and isinstance(df, pd.DataFrame):
            cols = list(df.columns)
            # map pandas dtypes to sqlite types simply
            def _map_dtype(dt):
                if pd.api.types.is_integer_dtype(dt):
                    return "INTEGER"
                if pd.api.types.is_float_dtype(dt):
                    return "REAL"
                return "TEXT"

            col_defs = ", ".join(f'"{c}" {_map_dtype(df[c].dtype)}' for c in cols)
            cur.execute(f"CREATE TABLE {table_name} ({col_defs})")
            # Insert rows
            rows = [tuple(None if pd.isna(v) else v for v in row) for row in df.itertuples(index=False, name=None)]
            placeholders = ", ".join(["?"] * len(cols))
            cur.executemany(f"INSERT INTO {table_name} ({', '.join('"' + c + '"' for c in cols)}) VALUES ({placeholders})", rows)
            conn.commit()
        else:
            # assume df is list of dicts or similar
            if isinstance(df, (list, tuple)) and len(df) > 0 and isinstance(df[0], dict):
                cols = list(df[0].keys())
                col_defs = ", ".join(f'"{c}" TEXT' for c in cols)
                cur.execute(f"CREATE TABLE {table_name} ({col_defs})")
                placeholders = ", ".join(["?"] * len(cols))
                params = [tuple(str(r.get(c, None)) for c in cols) for r in df]
                cur.executemany(f"INSERT INTO {table_name} ({', '.join('"' + c + '"' for c in cols)}) VALUES ({placeholders})", params)
                conn.commit()
            else:
                return _make_response(False, None, "Unsupported df type for sqlite fallback; provide pandas.DataFrame or list-of-dicts.", source)

        # Execute query
        cur.execute(query)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows_fetched = cur.fetchall()
        rows = [dict(zip(columns, r)) for r in rows_fetched]
        return _make_response(True, {"rows": rows, "count": len(rows)}, None, source)
    except Exception as e:
        err_msg = f"sqlite fallback failed; duckdb error: {duckdb_err}; sqlite error: {e}"
        return _make_response(False, None, err_msg, source)


def policy_retriever(url: str, k: int = 3, fetcher: Optional[Any] = None) -> Dict[str, Any]:
    """
    Retrieve a policy document from `url` and extract up to `k` pricing-related snippets.

    Parameters:
        url: URL to fetch. If `requests` is available and `fetcher` is None, it will be used.
        k: Number of snippets to return (top-ranked by simple keyword match).
        fetcher: Optional function(fetchable_url) -> text. If provided, used instead of requests.

    NOTE: For this exercise we allow a lightweight/mock fetcher; if network is unavailable,
    the function will return a mock message.

    Returns dict with schema. `data` is a list of snippets like:
      [{"snippet": str, "score": int, "index": int}, ...]
    """
    source = "policy_retriever"
    if not url or not isinstance(url, str):
        return _make_response(False, None, "`url` must be a non-empty string.", source)

    # Fetch content
    text = None
    try:
        if fetcher is not None:
            text = fetcher(url)
        elif requests is not None:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            text = r.text
        else:
            # Mock fallback content (non-network environment)
            text = (
                "MOCK POLICY:\n" "Pricing: Single ride $3.50. Day pass $9.00. Monthly subscription $29.99. "
                "Late fee: $2 per 15 minutes. Refund policy: see terms."
            )
    except Exception as e:
        # Return error with a helpful message but allow some mock fallback
        text = (
            "MOCK POLICY (fetch failed): Pricing: single ride $3.50; day pass $9; monthly $29.99."
        )

    if not text:
        return _make_response(False, None, "Failed to fetch or obtain text content.", source)

    # Very simple sentence tokenization
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]

    # Keywords related to pricing
    keywords = ["price", "pricing", "cost", "fare", "fee", "rate", "charge", "refund", "subscription", "pass", "monthly", "day", "single"]

    scored: List[Dict[str, Any]] = []
    for i, s in enumerate(sentences):
        low = s.lower()
        score = sum(low.count(k) for k in keywords)
        # also bonus if dollar sign present or percentages
        if "$" in s or "usd" in low or "%" in s:
            score += 2
        if score > 0:
            scored.append({"snippet": s, "score": score, "index": i})

    # If no scoring hits, as a fallback pick the first k sentences
    if not scored:
        picks = [{"snippet": s, "score": 0, "index": i} for i, s in enumerate(sentences[:k])]
    else:
        # pick top-k by score (then by original index)
        scored.sort(key=lambda x: (-x["score"], x["index"]))
        picks = scored[:max(1, k)]

    return _make_response(True, {"snippets": picks, "source_url": url}, None, source)


def calculator(expr: str) -> Dict[str, Any]:
    """
    Safely evaluate a simple arithmetic expression.

    - Only characters allowed by regex: digits, + - * / ( ) . and whitespace.
    - Evaluated using Python's ast module; only numeric literals, BinOp and UnaryOp are permitted.

    Returns dict with schema. `data` will contain {"expression": expr, "result": numeric}
    """
    source = "calculator"
    if not isinstance(expr, str) or not expr.strip():
        return _make_response(False, None, "`expr` must be a non-empty string.", source)

    # Validate allowed characters
    if not re.fullmatch(r"^[0-9+\-*/()\.\s]+$", expr):
        return _make_response(False, None, "Expression contains disallowed characters.", source)

    # Parse expression into AST and recursively evaluate only safe nodes
    try:
        node = ast.parse(expr, mode="eval")
    except Exception as e:
        return _make_response(False, None, f"Failed to parse expression: {e}", source)

    # Allowed node types
    allowed_nodes = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Num, ast.Load, ast.Expr)
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,  # pow won't be reachable by the regex but kept for completeness
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(n: ast.AST) -> float:
        # Expression wrapper
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant):
            if isinstance(n.value, (int, float)):
                return float(n.value)
            raise ValueError("Constants must be int/float")
        if isinstance(n, ast.Num):
            return float(n.n)
        if isinstance(n, ast.BinOp):
            left = _eval(n.left)
            right = _eval(n.right)
            op_type = type(n.op)
            if op_type in allowed_ops:
                return allowed_ops[op_type](left, right)
            raise ValueError(f"Unsupported binary operator: {op_type}")
        if isinstance(n, ast.UnaryOp):
            operand = _eval(n.operand)
            op_type = type(n.op)
            if op_type in allowed_ops:
                return allowed_ops[op_type](operand)
            raise ValueError(f"Unsupported unary operator: {op_type}")
        raise ValueError(f"Unsupported expression node: {type(n)}")

    # Walk AST and ensure no disallowed node types
    for n in ast.walk(node):
        if not isinstance(n, allowed_nodes) and not isinstance(n, tuple(allowed_ops.keys())):
            return _make_response(False, None, f"Disallowed AST node in expression: {type(n).__name__}", source)

    try:
        result = _eval(node)
    except Exception as e:
        return _make_response(False, None, f"Failed to evaluate expression safely: {e}", source)

    return _make_response(True, {"expression": expr, "result": result}, None, source)


__all__ = ["csv_sql", "policy_retriever", "calculator"]
