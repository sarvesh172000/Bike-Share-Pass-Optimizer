#!/usr/bin/env python3
"""
Acceptance tests for BikeShareOptimizerAgent.

Two cases:
1) membership_wins: many long rides and many e-bikes -> membership expected to win
2) pay_per_use_wins: few short rides -> pay-per-use expected to win

This script constructs DataFrames and injects a csv_sql tool that computes aggregates
from the DataFrame (the agent calls csv_sql(None, query)). It uses the agent's mock
policy and calculator to keep policy deterministic.
"""
from __future__ import annotations

import os
import sys

# Ensure project root is on sys.path so imports work when running this script directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from bike_share_agent import BikeShareOptimizerAgent


def make_csv_sql(df):
    """Return a csv_sql-like callable that ignores the incoming df/table and answers
    the agent's aggregate query using the provided DataFrame."""

    def csv_sql(_df_arg, query: str):
        # compute aggregates expected by the agent
        # df may be a pandas DataFrame or a plain list of dicts. Support both.
        if hasattr(df, 'columns'):
            # pandas-like
            total_rides = int(len(df))
            total_minutes = float(df['duration'].sum()) if 'duration' in df.columns else 0.0
            ebike_minutes = float(df.loc[df.get('is_ebike', 0) == 1, 'duration'].sum()) if 'is_ebike' in df.columns else 0.0
            ebike_rides = int((df.get('is_ebike', 0) == 1).sum()) if 'is_ebike' in df.columns else 0
        else:
            # expect a list of dicts
            total_rides = int(len(df))
            total_minutes = float(sum(r.get('duration', 0) for r in df))
            ebike_minutes = float(sum(r.get('duration', 0) for r in df if r.get('is_ebike') == 1))
            ebike_rides = int(sum(1 for r in df if r.get('is_ebike') == 1))

        rows = [{
            'total_rides': total_rides,
            'total_minutes': total_minutes,
            'ebike_minutes': ebike_minutes,
            'ebike_rides': ebike_rides,
        }]
        return {"success": True, "data": {"rows": rows, "count": 1}, "error": None, "source": "test_csv_sql", "ts": ""}

    return csv_sql


def run_case(name: str, df):
    print(f"--- Case: {name} ---")
    # For the 'membership_wins' case we provide a policy where monthly fee is low
    # relative to the high per-ride cost so membership should be recommended.
    if name == "membership_wins":
        def policy_membership_low(url: str, k: int = 3):
            snippets = [
                {"snippet": "Monthly subscription $20.00 includes 45 minutes per ride. E-bike surcharge $1.00.", "score": 3, "index": 0},
                {"snippet": "Single ride $8.50.", "score": 2, "index": 1},
                {"snippet": "Overage: $0.25 per minute after included minutes. Unlock fee $1.00.", "score": 2, "index": 2},
            ]
            return {"success": True, "data": {"snippets": snippets, "source_url": url}, "error": None, "source": "test_policy", "ts": ""}

        policy_tool = policy_membership_low
    else:
        policy_tool = BikeShareOptimizerAgent._mock_policy_retriever

    agent = BikeShareOptimizerAgent(
        csv_sql_tool=make_csv_sql(df),
        policy_tool=policy_tool,
        calculator_tool=BikeShareOptimizerAgent._mock_calculator,
    )

    out = agent.run(trips_table="trips")
    if not out.get("success"):
        print("Agent failed:", out.get("error"))
        return

    res = out["result"]
    print("Decision:", res.get("decision"))
    print("Casual cost:", res.get("casual_cost"), "Member cost:", res.get("member_cost"), "Savings:", res.get("savings"))
    print("Justification:", res.get("justification"))
    print("Citations:", res.get("citations"))
    print()


def main():
    # Case 1: membership should win (many long rides, many e-bikes)
    df1 = []
    df1.extend([{'duration': 60, 'is_ebike': 1} for _ in range(200)])
    df1.extend([{'duration': 60, 'is_ebike': 0} for _ in range(100)])

    # Case 2: pay-per-use should win (few short rides)
    df2 = [{'duration': 10, 'is_ebike': 0} for _ in range(6)]

    run_case("membership_wins", df1)
    run_case("pay_per_use_wins", df2)



if __name__ == "__main__":
    main()
