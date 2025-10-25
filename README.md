# Bike-Share Pass Optimizer

Overview
--------
This repository contains a small ReAct-style agent and a Streamlit UI that help evaluate whether a monthly bike-share membership makes financial sense for a user's uploaded trip data for a single month. The agent uses three MRKL-style tools:

- `csv_sql` — run SQL queries against an uploaded CSV/DataFrame to extract aggregates (duckdb preferred, sqlite fallback).
- `policy_retriever` — fetch (or mock) a pricing policy page and extract pricing-related snippets.
- `calculator` — safely evaluate simple arithmetic expressions.

The agent produces a decision ("Buy Monthly Membership" or "Pay Per Ride/Minute"), a short justification (3–6 sentences) with citations to snippets from the pricing policy, a cost breakdown (casual vs member), weekly tables, and per-step telemetry useful for auditing.

Project layout
--------------
- `mrkl_tools.py` — implementations of `csv_sql`, `policy_retriever`, and `calculator` with graceful fallbacks when optional libraries (pandas, duckdb, requests) are missing.
- `bike_share_agent.py` — `BikeShareOptimizerAgent` class. Implements a simple ReAct loop, uses the MRKL tools, parses policy snippets, computes costs, builds a justification and citations, and records per-step telemetry and trace.
- `streamlit_app.py` — Streamlit UI that:
  - Accepts uploaded CSVs, infers or computes `duration` if missing, provides e-bike mapping.
  - Injects a DataFrame-aware `csv_sql` wrapper into the agent so aggregates are computed directly from the uploaded data.
  - Exposes policy override widgets, per-user analysis, weekly statistics, break-even calculations, citations, and telemetry.
- `tests/acceptance_tests.py` — two acceptance cases (membership-favoring and pay-per-use-favoring) that inject a CSV/rows-aware `csv_sql` and run the agent; prints decision, costs, justification, citations, and trace.

What the agent produces and where that's implemented
---------------------------------------------------
The agent is designed to produce the following required outputs. Here is where each output is produced and how to find it in code:

1) Decision: “Buy Monthly Membership” or “Pay Per Ride/Minute”
   - File: `bike_share_agent.py`
   - Place: In `BikeShareOptimizerAgent.run()` after `casual_cost` and `member_cost` are computed. The choice is stored in the returned `final` result under `final["decision"]`.

2) Justification (3–6 sentences) with citations
   - File: `bike_share_agent.py`
   - Place: `run()` composes `sent1..sent4` and concatenates them into `final["justification"]`. The agent gathers a compact `final["citations"]` list of snippets (label + snippet text + index) chosen from the output of the `policy_retriever` tool.
   - `mrkl_tools.policy_retriever()` is responsible for fetching/parsing a policy page and returning candidate snippets.

3) Cost breakdown for the uploaded month
   - Core numbers (used by the agent): `bike_share_agent.py` computes `casual_cost` and `member_cost` using the parsed policy fields (monthly fee, included minutes, overage/minute, unlock fee, ebike surcharge) and aggregate trip statistics (total rides, total minutes, ebike rides/minutes). The values are returned in `final["casual_cost"]` and `final["member_cost"]`.
   - UI breakdown & break-even: `streamlit_app.py` computes and displays a detailed monthly breakdown, conservatively handling included minutes, per-ride surcharges, and optional unlock fees. Break-even rides per month are also computed and shown in the UI.

4) A small table by week: ride count, average duration, ebike usage share, spend
   - File: `streamlit_app.py`
   - Function: `_compute_weekly_stats(df)` — returns a DataFrame with weekly aggregates. The UI then computes per-week `casual_spend` and `member_variable_spend` and displays the table.

5) Assumptions & caveats
   - Policy parsing uses conservative defaults when fields are missing (see `_parse_policy_snippets()` in `bike_share_agent.py`).
   - Duration inference (seconds → minutes, milliseconds, or start/end timestamps) is handled in `streamlit_app.py`.
   - E-bike detection: the UI has a mapping flow which attempts to detect candidate columns and map them to a binary `is_ebike` column; if missing, `is_ebike` defaults to 0.

Telemetry, trace, and format
----------------------------
- `self.trace` (in `BikeShareOptimizerAgent`) is an ordered list of Thought/Action/Observation/Final Answer entries appended during the ReAct run. It is returned as part of `run()` under the `trace` key.
- `self.step_logs` records per-tool-call telemetry entries created by `_call_tool_with_telemetry()`; each entry contains:
  - `tool`: label (e.g., "csv_sql", "policy_retriever", "calculator")
  - `args_hash`: short SHA of the call arguments (for correlating tool inputs with outputs without revealing raw data)
  - `latency_ms`: elapsed tool call time in milliseconds
  - `success`: boolean
  - `stop_reason`: null or error string
  - `ts`: timestamp (start time)
  - Optional `source`: tool response `source` field

The agent attaches telemetry to the final result as `final["telemetry"]`. The Streamlit app exposes telemetry in an expander so you can audit tool calls.

Policy snippet format
---------------------
A `policy_retriever` response `data` contains `snippets`: a list of objects like

```
{"snippet": "Monthly subscription $29.99 includes 45 minutes per ride.", "score": 3, "index": 0}
```

The agent parses snippets with regex heuristics in `_parse_policy_snippets()` in `bike_share_agent.py`. It looks for things like `$X` amounts, "included X minutes", "$Y per Z minutes" (normalized to per-minute), e-bike surcharges, and unlock fees. When fields are absent, the agent uses conservative defaults.

How to run
----------
From the project root:

- Run the acceptance tests (prints sample runs):

```bash
python3 tests/acceptance_tests.py
```

- Run the Streamlit UI (interactive):

```bash
streamlit run streamlit_app.py
```

Notes:
- `streamlit_app.py` expects the uploaded CSV to include either a `duration` column (minutes) or start/end timestamps or a seconds/ms duration column; the app attempts to infer `duration` when possible.
- Some optional libraries used for convenience (pandas, duckdb, requests) are not strictly required: the code contains fallbacks. If you plan to run a production UI, install the optional packages for performance and robustness:

```bash
python -m pip install pandas duckdb requests streamlit
```

Acceptance test behavior
------------------------
`tests/acceptance_tests.py` builds two synthetic datasets and calls the agent with an injected `csv_sql` tool that directly computes the aggregates the agent expects. The script prints the decision, casual/member costs, the 3–6 sentence justification, and the citations list.

Where to change assumptions
--------------------------
- Monthly fee / included minutes semantics: `bike_share_agent._parse_policy_snippets()` and the place where `member_overage_minutes` is computed in `run()` determine how included minutes are interpreted (current conservative interpretation: included minutes per ride; member overage calculated as max(total_minutes - included * total_rides, 0)).
- If you want included minutes to be per-month for members, change the member overage calculation in `bike_share_agent.run()` and the Streamlit monthly breakdown code accordingly.

Extending & TODOs
------------------
- Add unit tests for parsing edge cases in `mrkl_tools.policy_retriever()` and `bike_share_agent._parse_policy_snippets()`.
- Improve policy parsing for more complex policies (per-minute vs per-ride ebike surcharges, time-of-day pricing, tiered passes).
- Add a small JSON export utility (agent result -> `agent_result_YYYYMM.json`) for reproducible evidence.
- Add more robust input validation for the Streamlit policy override boxes.
- Add CI step to run acceptance tests.

Assumptions and caveats (short)
-------------------------------
- The agent uses heuristic parsing of policy text and conservative defaults when values are missing — this can change outcomes.
- E-bike detection depends on the presence or mapping of an `is_ebike` indicator in the CSV; absent indicators default to `classic` (is_ebike=0).
- The agent computes member overage by approximating per-ride included minutes as `included_minutes * total_rides`. If you prefer per-month included minutes, the calculation should be updated explicitly.

Contact and next steps
----------------------
If you'd like, I can:
- Add a small `save_result.py` helper that writes the `final` JSON to disk when the agent runs.
- Add unit tests for parsing and calculator.
- Change the member-included-minutes semantics (per-ride vs per-month) and re-run the acceptance tests.

License
-------
This repository is provided as-is for educational/homework purposes. Adapt and re-use code as you like.
