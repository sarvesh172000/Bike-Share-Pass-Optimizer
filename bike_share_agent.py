"""
bike_share_agent.py

Implements BikeShareOptimizerAgent which orchestrates a small ReAct loop using three MRKL tools:
 - policy_retriever(url, k)
 - csv_sql(df_or_table, query)
 - calculator(expr)

The agent logs the Thought/Action/Observation trace and computes both Casual and Member costs
using the retrieved policy and trip statistics. The file includes mock tool implementations so
the class can run standalone for demo/testing.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional
import time
import hashlib
import json

try:
    # Try to import the tools implemented earlier
    from mrkl_tools import csv_sql as _csv_sql_tool, policy_retriever as _policy_tool, calculator as _calc_tool
except Exception:
    _csv_sql_tool = None
    _policy_tool = None
    _calc_tool = None


class BikeShareOptimizerAgent:
    """Agent that runs a ReAct-style loop to compare Casual vs Member costs.

    Constructor accepts optional tool callables to allow dependency injection for tests.
    """

    def __init__(
        self,
        csv_sql_tool: Optional[Callable[..., Dict[str, Any]]] = None,
        policy_tool: Optional[Callable[..., Dict[str, Any]]] = None,
        calculator_tool: Optional[Callable[..., Dict[str, Any]]] = None,
        policy_url: str = "mock://policy",
    ) -> None:
        self.csv_sql = csv_sql_tool or _csv_sql_tool or self._mock_csv_sql
        self.policy_retriever = policy_tool or _policy_tool or self._mock_policy_retriever
        self.calculator = calculator_tool or _calc_tool or self._mock_calculator
        self.policy_url = policy_url
        self.trace: List[Dict[str, Any]] = []

        # Internal policy state extracted after calling policy_retriever
        self.policy: Dict[str, Any] = {}
        # per-step telemetry logs
        self.step_logs = []

    # --------------------------- Trace helpers ---------------------------
    def _log_thought(self, text: str) -> None:
        self.trace.append({"type": "Thought", "text": text})

    def _log_action(self, text: str) -> None:
        self.trace.append({"type": "Action", "text": text})

    def _log_observation(self, text: str) -> None:
        self.trace.append({"type": "Observation", "text": text})

    def _log_final(self, text: str) -> None:
        self.trace.append({"type": "Final Answer", "text": text})

    # --------------------------- Tool-call telemetry ---------------------------
    def _args_hash(self, args: tuple, kwargs: dict) -> str:
        try:
            payload = json.dumps([args, kwargs], default=str, sort_keys=True)
        except Exception:
            payload = repr((args, kwargs))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def _call_tool_with_telemetry(self, tool_label: str, func: Callable, *args, **kwargs) -> Dict[str, Any]:
        """Call a tool and record per-step telemetry: tool label, args hash, latency, success, stop reason."""
        start = time.time()
        ah = self._args_hash(args, kwargs)
        try:
            resp = func(*args, **kwargs)
            success = bool(resp and resp.get("success"))
            stop_reason = None if success else resp.get("error") or "failed"
        except Exception as e:
            resp = {"success": False, "error": str(e)}
            success = False
            stop_reason = str(e)
        end = time.time()
        entry = {
            "tool": tool_label,
            "args_hash": ah,
            "latency_ms": round((end - start) * 1000, 1),
            "success": success,
            "stop_reason": stop_reason or "completed",
            "ts": start,
        }
        # include source if tool response has it
        try:
            if resp and isinstance(resp, dict) and resp.get("source"):
                entry["source"] = resp.get("source")
        except Exception:
            pass
        self.step_logs.append(entry)
        return resp

    # --------------------------- Policy parsing ---------------------------
    def _parse_policy_snippets(self, snippets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract numeric policy parameters from snippets with Regex heuristics.

        Recognizes common tokens:
        - monthly subscription / monthly fee: $X
        - single ride / single trip / pay-per-ride: $X
        - day pass / daily pass: $X
        - included X minutes: X minutes included
        - $Y per Z minute(s) -> overage rate
        - e-bike surcharge: $X (per ride or per minute if specified)
        - unlock fee: $X (per ride)

        Returns a dict of extracted policy values (floats or ints) with sensible defaults when missing.
        """
        text = " ".join(s.get("snippet", "") for s in snippets)
        low = text.lower()

        def _find_currency(label: str) -> Optional[float]:
            # find patterns like 'label $X' or '$X label'
            m = re.search(rf"{label}[^$0-9]*\$?\s*([0-9]+(?:\.[0-9]+)?)", low)
            if m:
                try:
                    return float(m.group(1))
                except Exception:
                    return None
            return None

        def _find_any_currency() -> Optional[float]:
            m = re.search(r"\$(\d+(?:\.\d+)?)", low)
            if m:
                return float(m.group(1))
            return None

        def _find_included_minutes() -> Optional[int]:
            m = re.search(r"included\s*(?:minutes|minute|mins|min)\s*(?:[:\-]?\s*)?(\d+)", low)
            if m:
                return int(m.group(1))
            # alternative: "first 45 minutes"
            m2 = re.search(r"first\s*(\d+)\s*(?:minutes|minute|mins|min)", low)
            if m2:
                return int(m2.group(1))
            return None

        def _find_overage_per_minute() -> Optional[float]:
            # matches '$0.25 per minute' or '$2 per 15 minutes' -> normalize to per-minute
            m = re.search(r"\$(\d+(?:\.\d+)?)\s*per\s*(\d+)?\s*(?:minutes|minute|mins|min)", low)
            if m:
                val = float(m.group(1))
                denom = int(m.group(2)) if m.group(2) else 1
                return val / denom
            return None

        policy: Dict[str, Any] = {}
        policy["monthly_fee"] = _find_currency("monthly") or _find_currency("subscription") or _find_currency("member")
        policy["single_ride_fee"] = _find_currency("single") or _find_currency("per ride") or _find_any_currency()
        policy["day_pass_fee"] = _find_currency("day pass") or _find_currency("day")
        policy["included_minutes"] = _find_included_minutes() or 0
        policy["overage_per_minute"] = _find_overage_per_minute() or 0.0
        # e-bike surcharge: look for 'e-bike' followed by $X
        m = re.search(r"e-?bike[^$0-9]{0,10}\$?\s*(\d+(?:\.\d+)?)", low)
        policy["ebike_surcharge"] = float(m.group(1)) if m else 0.0
        # unlock fee
        m2 = re.search(r"unlock[^$0-9]{0,10}\$?\s*(\d+(?:\.\d+)?)", low)
        policy["unlock_fee"] = float(m2.group(1)) if m2 else 0.0

        # Provide conservative defaults if nothing detected
        if policy["monthly_fee"] is None:
            policy["monthly_fee"] = 29.99
        if policy["single_ride_fee"] is None:
            policy["single_ride_fee"] = 3.50
        if policy["day_pass_fee"] is None:
            policy["day_pass_fee"] = 9.00

        return policy

    # --------------------------- ReAct-run ---------------------------
    def run(self, trips_table: str = "trips") -> Dict[str, Any]:
        """Execute the ReAct loop and return a result dict with trace and decision.

        trips_table: name of the SQL table the csv_sql tool expects. In many setups the CSV/DF
        will be registered under this name in the sql tool.
        """
        # Thought 1
        self._log_thought("I need the pricing data from policy; I'll call policy_retriever.")
        self._log_action(f"Call policy_retriever(url={self.policy_url}, k=5)")
        pol_resp = self._call_tool_with_telemetry("policy_retriever", self.policy_retriever, self.policy_url, k=5)
        self._log_observation(f"policy_retriever response: success={pol_resp.get('success')} error={pol_resp.get('error')}")

        if not pol_resp.get("success"):
            # Continue with mock snippets or return failure
            snippets = []
        else:
            snippets = pol_resp.get("data", {}).get("snippets", [])

        # Parse policy
        self._log_thought("Parse pricing snippets to structured policy parameters.")
        self._log_action("Parse snippets -> policy parameters")
        policy = self._parse_policy_snippets(snippets)
        self.policy = policy
        self._log_observation(f"Parsed policy: {policy}")

        # Thought 2: get trip stats
        self._log_thought("I need trip statistics: total rides, total minutes, e-bike minutes, e-bike rides.")
        # Use a single aggregate SQL query against trips_table
        query = (
            f"SELECT COUNT(*) AS total_rides, SUM(duration) AS total_minutes, "
            f"SUM(CASE WHEN is_ebike=1 THEN duration ELSE 0 END) AS ebike_minutes, "
            f"SUM(CASE WHEN is_ebike=1 THEN 1 ELSE 0 END) AS ebike_rides "
            f"FROM {trips_table};"
        )
        self._log_action(f"Call csv_sql(table={trips_table}, query={query})")
        stats_resp = self._call_tool_with_telemetry("csv_sql", self.csv_sql, None, query)  # many csv_sql implementations accept df OR table registered internally
        self._log_observation(f"csv_sql response: success={stats_resp.get('success')} error={stats_resp.get('error')}")

        if not stats_resp.get("success"):
            # If csv_sql failed, abort with observation
            self._log_final("Failed to obtain trip statistics; cannot continue.")
            return {"success": False, "error": stats_resp.get("error"), "trace": self.trace}

        rows = stats_resp.get("data", {}).get("rows", [])
        if not rows:
            self._log_final("Trip statistics query returned no rows.")
            return {"success": False, "error": "no data", "trace": self.trace}

        row = rows[0]
        # normalize keys (sqlite may return bytes or strings)
        total_rides = int(row.get("total_rides") or 0)
        total_minutes = float(row.get("total_minutes") or 0.0)
        ebike_minutes = float(row.get("ebike_minutes") or 0.0)
        ebike_rides = int(row.get("ebike_rides") or 0)

        stats = {
            "total_rides": total_rides,
            "total_minutes": total_minutes,
            "ebike_minutes": ebike_minutes,
            "ebike_rides": ebike_rides,
        }
        self._log_observation(f"Trip stats: {stats}")

        # Thought 3: Calculate Casual Cost
        self._log_thought("Calculate total Casual Cost using casual per-ride price, unlocks, e-bike surcharges.")
        # Components
        casual_per_ride = policy.get("single_ride_fee", 3.50)
        unlock_fee = policy.get("unlock_fee", 0.0)
        ebike_surcharge = policy.get("ebike_surcharge", 0.0)

        # Assume e-bike surcharge is per-ride unless policy suggests per-minute (we'll detect later)
        casual_components = []
        casual_components.append((f"{casual_per_ride}", f"casual_per_ride * total_rides ({casual_per_ride} * {total_rides})"))
        if unlock_fee:
            casual_components.append((f"{unlock_fee}", f"unlock_fee * total_rides ({unlock_fee} * {total_rides})"))
        if ebike_surcharge:
            # treat as per e-bike ride
            casual_components.append((f"{ebike_surcharge}", f"ebike_surcharge * ebike_rides ({ebike_surcharge} * {ebike_rides})"))

        # Build a calculator expression string
        casual_expr_parts = []
        for val, label in casual_components:
            # val is number as string
            if "ebike" in label:
                casual_expr_parts.append(f"{val} * {ebike_rides}")
            else:
                casual_expr_parts.append(f"{val} * {total_rides}")

        casual_expr = " + ".join(casual_expr_parts) if casual_expr_parts else "0"
        self._log_action(f"Call calculator(expr='{casual_expr}')")
        casual_calc = self._call_tool_with_telemetry("calculator", self.calculator, casual_expr)
        self._log_observation(f"calculator (casual) response: success={casual_calc.get('success')} error={casual_calc.get('error')}")

        if not casual_calc.get("success"):
            self._log_final("Failed to calculate casual cost.")
            return {"success": False, "error": casual_calc.get("error"), "trace": self.trace}

        casual_cost = float(casual_calc.get("data", {}).get("result", 0.0))

        # Thought 4: Calculate Member Cost
        self._log_thought("Calculate total Member Cost using monthly fee + overage + e-bike surcharges (if applicable).")
        monthly = policy.get("monthly_fee", 29.99)
        included = int(policy.get("included_minutes", 0))
        overage_per_min = float(policy.get("overage_per_minute", 0.0))

        # Compute total member overage minutes: sum(max(duration - included, 0))
        # We don't have per-ride durations, so approximate by: max(total_minutes - included * total_rides, 0)
        total_included_minutes = included * total_rides
        member_overage_minutes = max(total_minutes - total_included_minutes, 0.0)

        member_expr_parts = [f"{monthly}"]
        if overage_per_min and member_overage_minutes > 0:
            member_expr_parts.append(f"{overage_per_min} * {member_overage_minutes}")
        # e-bike surcharge for members: assume same per-ride surcharge applies
        if ebike_surcharge and ebike_rides > 0:
            member_expr_parts.append(f"{ebike_surcharge} * {ebike_rides}")

        member_expr = " + ".join(member_expr_parts)
        self._log_action(f"Call calculator(expr='{member_expr}')")
        member_calc = self._call_tool_with_telemetry("calculator", self.calculator, member_expr)
        self._log_observation(f"calculator (member) response: success={member_calc.get('success')} error={member_calc.get('error')}")

        if not member_calc.get("success"):
            self._log_final("Failed to calculate member cost.")
            return {"success": False, "error": member_calc.get("error"), "trace": self.trace}

        member_cost = float(member_calc.get("data", {}).get("result", 0.0))

        # Thought 5: Compare and produce final answer
        self._log_thought("Compare casual and member costs and formulate recommendation.")
        if member_cost < casual_cost:
            decision_label = "Buy Monthly Membership"
            savings = casual_cost - member_cost
        else:
            decision_label = "Pay Per Ride/Minute"
            savings = member_cost - casual_cost

        # Build concise justification (3-6 sentences) with citations to policy snippets when available.
        def _find_snippet_by_keywords(keywords: List[str]):
            for i, s in enumerate(snippets):
                txt = s.get("snippet", "").lower()
                if all(k.lower() in txt for k in keywords):
                    return i, s
            return None, None

        # Try to find helpful snippets
        idx_monthly, s_monthly = _find_snippet_by_keywords(["monthly", "include"]) if snippets else (None, None)
        idx_single, s_single = _find_snippet_by_keywords(["single ride"]) if snippets else (None, None)
        idx_ebike, s_ebike = _find_snippet_by_keywords(["e-bike"]) if snippets else (None, None)
        idx_unlock, s_unlock = _find_snippet_by_keywords(["unlock"]) if snippets else (None, None)

        # Compose sentences
        sent1 = f"Recommendation: {decision_label}."
        sent2 = f"Estimated totals: casual = ${round(casual_cost,2)}; member = ${round(member_cost,2)}; estimated savings = ${round(savings,2)}." 

        # Reference included minutes and membership price when available
        sent3_parts = []
        if s_monthly:
            sent3_parts.append(f"Policy: '{s_monthly.get('snippet')}'")
        elif policy.get("monthly_fee") is not None:
            sent3_parts.append(f"Parsed monthly fee = ${policy.get('monthly_fee')}")

        if s_single:
            sent3_parts.append(f"Policy: '{s_single.get('snippet')}'")
        elif policy.get("single_ride_fee") is not None:
            sent3_parts.append(f"Parsed single-ride fee = ${policy.get('single_ride_fee')}")

        sent3 = " ".join(sent3_parts) if sent3_parts else "Membership vs per-ride pricing considered from parsed policy values."

        sent4_parts = []
        if s_ebike:
            sent4_parts.append(f"E-bike rules: '{s_ebike.get('snippet')}'")
        elif policy.get("ebike_surcharge"):
            sent4_parts.append(f"Parsed e-bike surcharge = ${policy.get('ebike_surcharge')}")
        if s_unlock:
            sent4_parts.append(f"Unlock/fees: '{s_unlock.get('snippet')}'")
        elif policy.get("unlock_fee"):
            sent4_parts.append(f"Parsed unlock fee = ${policy.get('unlock_fee')}")

        sent4 = " ".join(sent4_parts) if sent4_parts else "No explicit e-bike or unlock fees found in snippets."

        # Trim to 3-6 sentences; we have 4 constructed sentences (sent1..sent4)
        justification = " ".join([sent1, sent2, sent3, sent4])

        # Provide a compact list of citation snippets used so callers can show exact sources
        citations = []
        for label, s in [("monthly", s_monthly), ("single_ride", s_single), ("ebike", s_ebike), ("unlock", s_unlock)]:
            if s:
                citations.append({"label": label, "snippet": s.get("snippet"), "index": s.get("index")})

        final = {
            "policy": policy,
            "stats": stats,
            "casual_cost": round(casual_cost, 2),
            "member_cost": round(member_cost, 2),
            "decision": decision_label,
            "savings": round(savings, 2),
            "justification": justification,
            "citations": citations,
        }

        # Log final with a concise summary
        self._log_final(f"Decision: {final['decision']}; casual={final['casual_cost']} member={final['member_cost']} savings={final['savings']}")

        # Attach telemetry to result for callers that want per-step logs
        final["telemetry"] = list(self.step_logs)

        return {"success": True, "result": final, "trace": self.trace}

    # --------------------------- Mock tools ---------------------------
    @staticmethod
    def _mock_policy_retriever(url: str, k: int = 3) -> Dict[str, Any]:
        # Return a mock policy response with snippets similar to the earlier mrkl_tools mock
        snippets = [
            {"snippet": "Monthly subscription $29.99 includes 45 minutes per ride. E-bike surcharge $1.00.", "score": 3, "index": 0},
            {"snippet": "Single ride $3.50. Day pass $9.00.", "score": 2, "index": 1},
            {"snippet": "Overage: $0.25 per minute after included minutes. Unlock fee $1.00.", "score": 2, "index": 2},
        ]
        return {"success": True, "data": {"snippets": snippets, "source_url": url}, "error": None, "source": "mock_policy", "ts": ""}

    @staticmethod
    def _mock_csv_sql(df: Any, query: str) -> Dict[str, Any]:
        # Return mock aggregates so agent can compute costs. These numbers are chosen for demo.
        rows = [
            {
                "total_rides": 200,
                "total_minutes": 6000,  # average 30 minutes per ride
                "ebike_minutes": 1200,
                "ebike_rides": 80,
            }
        ]
        return {"success": True, "data": {"rows": rows, "count": 1}, "error": None, "source": "mock_csv_sql", "ts": ""}

    @staticmethod
    def _mock_calculator(expr: str) -> Dict[str, Any]:
        # Very small safe evaluator for demo: allow digits + - * / () and whitespace
        if not re.fullmatch(r"^[0-9+\-*/().\s]+$", expr):
            return {"success": False, "data": None, "error": "disallowed characters in expression", "source": "mock_calc", "ts": ""}
        try:
            # Use Python's eval on a restricted expression by compiling AST and ensuring safety
            import ast, operator

            node = ast.parse(expr, mode="eval")
            allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Constant, ast.Load)
            for n in ast.walk(node):
                if not isinstance(n, allowed) and not isinstance(n, tuple([ast.Add, ast.Sub, ast.Mult, ast.Div, ast.UAdd, ast.USub])):
                    return {"success": False, "data": None, "error": f"disallowed AST node {type(n).__name__}", "source": "mock_calc", "ts": ""}
            result = eval(compile(node, filename="<ast>", mode="eval"))
            return {"success": True, "data": {"expression": expr, "result": float(result)}, "error": None, "source": "mock_calc", "ts": ""}
        except Exception as e:
            return {"success": False, "data": None, "error": str(e), "source": "mock_calc", "ts": ""}


if __name__ == "__main__":
    
    agent = BikeShareOptimizerAgent()
    out = agent.run(trips_table="trips")
    print("Result:")
    print(out.get("result"))
    print("Trace: (last few entries)")
    for entry in agent.trace[-8:]:
        print(entry)
