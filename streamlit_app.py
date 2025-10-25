"""
Streamlit app for BikeShareOptimizerAgent

UI features:
 - CSV uploader for trips
 - Text input for pricing policy URL
 - Run button to execute the agent
 - Timeline panel showing Thought/Action/Observation/Final Answer trace
 - Results panel showing decision, cost breakdown, weekly statistics table, and citations

This app uses the `BikeShareOptimizerAgent` from `bike_share_agent.py`. If the project
has `mrkl_tools` available, those real tools are used; otherwise the agent will use
its built-in mock tools.
"""
from __future__ import annotations

import io
import datetime
import streamlit as st
import pandas as pd
from typing import Any

from bike_share_agent import BikeShareOptimizerAgent

try:
    import mrkl_tools
except Exception:
    mrkl_tools = None


st.set_page_config(page_title="Bike Share Pass Optimizer", layout="wide")

st.title("Bike Share Pass Optimizer")
st.markdown("Upload your trips CSV and a pricing URL, then click Run to see whether a member pass saves money.")

with st.sidebar:
    st.header("Inputs")
    # persist uploader and policy URL in session_state so interactions don't clear them
    uploaded_file = st.file_uploader(
        "Upload trips CSV (must include 'duration' column; optional 'is_ebike' and start time)",
        type=["csv"],
        key="uploaded_file",
    )
    policy_url = st.text_input("Pricing policy URL", value="mock://policy", key="policy_url")

    # Use session_state-run flag to avoid losing state when widgets cause reruns
    if "run" not in st.session_state:
        st.session_state.run = False

    def _set_run_true():
        st.session_state.run = True

    def _reset_all():
        # reset run and mapping but keep uploaded file
        st.session_state.run = False
        if "ebike_col" in st.session_state:
            del st.session_state["ebike_col"]

    run_btn_col, reset_btn_col = st.columns([1, 1])
    with run_btn_col:
        st.button("Run", on_click=_set_run_true)
    with reset_btn_col:
        st.button("Reset", on_click=_reset_all)

def _find_start_column(df: pd.DataFrame) -> Any:
    # heuristics to find a start-time column
    candidates = [c for c in df.columns if c.lower() in ("start_time", "started_at", "start", "starttime", "started")]
    if candidates:
        return candidates[0]
    # fallback: look for any datetime-like column
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower():
            return c
    return None

def _compute_weekly_stats(df: pd.DataFrame) -> pd.DataFrame:
    # Make a copy and ensure required columns exist and are typed correctly
    df2 = df.copy()
    # Ensure duration exists and is numeric
    if "duration" not in df2.columns:
        df2["duration"] = 0.0
    df2["duration"] = pd.to_numeric(df2["duration"], errors="coerce").fillna(0.0)

    # Ensure is_ebike column exists and is 0/1
    if "is_ebike" not in df2.columns:
        df2["is_ebike"] = 0
    else:
        try:
            df2["is_ebike"] = pd.to_numeric(df2["is_ebike"], errors="coerce").fillna(0).astype(int).clip(0, 1)
        except Exception:
            df2["is_ebike"] = df2["is_ebike"].astype(str).str.lower().apply(lambda v: 1 if any(tok in v for tok in ("ebike", "e-bike", "electric")) else 0)

    start_col = _find_start_column(df2)
    if start_col is None:
        # no start time -> return an overall summary
        summary = {
            "week_start": ["overall"],
            "total_rides": [len(df2)],
            "total_minutes": [df2["duration"].sum()],
            "ebike_minutes": [df2.loc[df2["is_ebike"] == 1, "duration"].sum()],
        }
        return pd.DataFrame(summary)

    # parse start times and drop rows with invalid start
    df2[start_col] = pd.to_datetime(df2[start_col], errors="coerce")
    df2 = df2.dropna(subset=[start_col])
    # week_start as ISO date for grouping
    df2["week_start"] = df2[start_col].dt.to_period("W").apply(lambda r: r.start_time.date())

    # Aggregate per week
    total_rides = df2.groupby("week_start").size().rename("total_rides")
    total_minutes = df2.groupby("week_start")["duration"].sum().rename("total_minutes")
    ebike_minutes = df2.loc[df2["is_ebike"] == 1].groupby("week_start")["duration"].sum().rename("ebike_minutes")

    agg = pd.concat([total_rides, total_minutes, ebike_minutes], axis=1).fillna(0).reset_index()
    # ensure numeric types
    agg["total_rides"] = agg["total_rides"].astype(int)
    agg["total_minutes"] = agg["total_minutes"].astype(float)
    agg["ebike_minutes"] = agg["ebike_minutes"].astype(float)

    return agg

def main():
    st.sidebar.markdown("---")
    # (intro text removed per user request)

    # Placeholder for results
    result_container = st.container()
    trace_container = st.container()

    if st.session_state.get("run", False):
        if uploaded_file is None:
            st.warning("Please upload a trips CSV before running the optimizer.")
            return

        # Read CSV into DataFrame
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")
            return

        # Ensure a duration column exists (in minutes). Try to infer/compute it from common alternatives.
        def _compute_duration_if_missing(df: pd.DataFrame):
            if "duration" in df.columns:
                return df, None

            # Common columns that store seconds
            seconds_candidates = [
                "duration_seconds",
                "trip_duration_seconds",
                "duration_s",
                "trip_seconds",
                "trip_duration_s",
            ]
            for c in seconds_candidates:
                if c in df.columns:
                    try:
                        df["duration"] = pd.to_numeric(df[c], errors="coerce") / 60.0
                        return df, f"Computed 'duration' from '{c}' (converted seconds -> minutes)."
                    except Exception:
                        continue

            # Milliseconds
            if "duration_ms" in df.columns:
                try:
                    df["duration"] = pd.to_numeric(df["duration_ms"], errors="coerce") / 1000.0 / 60.0
                    return df, "Computed 'duration' from 'duration_ms' (ms -> minutes)."
                except Exception:
                    pass

            # Start / end timestamp pairs
            start_candidates = ["start_time", "started_at", "start", "starttime", "started"]
            end_candidates = ["end_time", "ended_at", "end", "endtime", "ended"]
            found_pair = None
            for s in start_candidates:
                for e in end_candidates:
                    if s in df.columns and e in df.columns:
                        found_pair = (s, e)
                        break
                if found_pair:
                    break

            if found_pair:
                s, e = found_pair
                try:
                    df[s] = pd.to_datetime(df[s], errors="coerce")
                    df[e] = pd.to_datetime(df[e], errors="coerce")
                    df["duration"] = (df[e] - df[s]).dt.total_seconds() / 60.0
                    return df, f"Computed 'duration' as ({e} - {s}) in minutes."
                except Exception:
                    pass

            # Another fallback: look for any column with 'duration' in its name
            for c in df.columns:
                if "duration" in c.lower():
                    try:
                        df["duration"] = pd.to_numeric(df[c], errors="coerce")
                        return df, f"Copied/converted duration from column '{c}'."
                    except Exception:
                        continue

            return df, None

        df, computed_msg = _compute_duration_if_missing(df)
        if "duration" not in df.columns or df["duration"].isna().all():
            st.error("CSV must contain a 'duration' column (minutes), or supply start/end timestamps or a duration in seconds/ms.")
            return
        if computed_msg:
            st.info(computed_msg)

        # ----- E-bike column detection & mapping UI -----
        st.subheader("E-bike column mapping")
        # auto-detect candidate columns by name
        def _detect_ebike_candidates(df):
            name_keys = ["ebike", "e_bike", "e-bike", "rideable", "ride_type", "bike_type", "bike"]
            candidates = [c for c in df.columns if any(k in c.lower() for k in name_keys)]
            # also detect columns by sample values
            for c in df.columns:
                try:
                    samples = df[c].dropna().astype(str).str.lower().unique()[:10]
                except Exception:
                    samples = []
                for s in samples:
                    if any(tok in s for tok in ("ebike", "e-bike", "electric", "e-bike", "eb")):
                        if c not in candidates:
                            candidates.append(c)
                            break
            return candidates

        ebike_candidates = _detect_ebike_candidates(df)
        options = ["(none)"] + ebike_candidates
        # persist selected column in session_state so selecting doesn't clear run flag
        if "ebike_col" not in st.session_state:
            # choose a sensible default
            default = "(none)"
            if "is_ebike" in df.columns:
                default = "is_ebike"
            elif ebike_candidates:
                default = ebike_candidates[0]
            st.session_state.ebike_col = default

        selected_col = st.selectbox(
            "Select column that indicates e-bike rides (or choose None)", options, index=options.index(st.session_state.ebike_col), key="ebike_col"
        )

        # build a mapped dataframe that will be used by the SQL wrapper
        df_mapped = df.copy()
        mapping_msg = None
        if selected_col and selected_col != "(none)":
            # create is_ebike column from selected_col
            # First try numeric conversion but only use it if it yields meaningful numeric flags
            numeric_conv = pd.to_numeric(df_mapped[selected_col], errors="coerce")
            # Determine whether numeric conversion produced any non-zero values
            has_nonzero_numeric = numeric_conv.fillna(0).astype(float).abs().sum() > 0
            # Determine whether the original column looks largely non-numeric (contains letters)
            sample_vals = df_mapped[selected_col].dropna().astype(str)
            has_alpha = sample_vals.str.contains(r"[a-zA-Z]").any() if not sample_vals.empty else False

            if has_nonzero_numeric and not has_alpha:
                # use numeric mapping
                df_mapped["is_ebike"] = numeric_conv.fillna(0).astype(int).clip(0, 1)
                mapping_msg = f"Mapped 'is_ebike' from column '{selected_col}' (numeric)."
            else:
                # map common string values
                def _map_val(v):
                    s = str(v).lower().strip()
                    if s in ("1", "true", "t", "yes", "y"):
                        return 1
                    if "ebike" in s or "e-bike" in s or "electric" in s:
                        return 1
                    return 0

                df_mapped["is_ebike"] = df_mapped[selected_col].apply(_map_val)
                mapping_msg = f"Mapped 'is_ebike' from column '{selected_col}' (string mapping)."
        else:
            # ensure column exists as zeros
            df_mapped["is_ebike"] = 0
            mapping_msg = "No e-bike column selected; defaulted 'is_ebike' to 0 for all rows."

        st.info(mapping_msg)
        with st.expander("Preview first 10 rows (post-mapping)"):
            st.dataframe(df_mapped.head(10))

        # replace df used later by the mapped version
        df = df_mapped

        # Prepare csv_sql wrapper that ignores the placeholder df arg and uses uploaded df
        def csv_sql_wrapper(_df_placeholder: Any, query: str):
            # Use mrkl_tools.csv_sql if available, otherwise run a simple sqlite fallback here
            # Ensure required columns exist before running SQL: add 'is_ebike' default 0 if missing
            df_local = df.copy()
            if "is_ebike" not in df_local.columns:
                df_local["is_ebike"] = 0
            else:
                # coerce to 0/1 integers
                try:
                    df_local["is_ebike"] = df_local["is_ebike"].astype(int).fillna(0).clip(0, 1)
                except Exception:
                    # fallback: map truthy values to 1
                    df_local["is_ebike"] = df_local["is_ebike"].apply(lambda v: 1 if str(v).lower() in ("1", "true", "t", "yes") else 0)

            # If the query matches the agent's aggregate query, compute aggregates directly from df_local
            agg_pattern = (
                "select count(*) as total_rides"  # a simple fingerprint of the aggregate query
            )
            if agg_pattern in query.lower():
                try:
                    total_rides = int(len(df_local))
                    total_minutes = float(df_local["duration"].sum())
                    ebike_minutes = float(df_local.loc[df_local["is_ebike"] == 1, "duration"].sum())
                    ebike_rides = int(df_local.loc[df_local["is_ebike"] == 1].shape[0])
                    rows = [{
                        "total_rides": total_rides,
                        "total_minutes": total_minutes,
                        "ebike_minutes": ebike_minutes,
                        "ebike_rides": ebike_rides,
                    }]
                    return {"success": True, "data": {"rows": rows, "count": 1}, "error": None, "source": "agg_wrapper", "ts": datetime.datetime.utcnow().isoformat() + "Z"}
                except Exception as e:
                    return {"success": False, "data": None, "error": f"agg wrapper failed: {e}", "source": "agg_wrapper", "ts": datetime.datetime.utcnow().isoformat() + "Z"}

            if mrkl_tools is not None and hasattr(mrkl_tools, "csv_sql"):
                return mrkl_tools.csv_sql(df_local, query)
            # simple sqlite fallback using pandas
            try:
                import sqlite3

                conn = sqlite3.connect(":memory:")
                df_local.to_sql("trips", conn, index=False, if_exists="replace")
                cur = conn.cursor()
                cur.execute(query)
                cols = [d[0] for d in cur.description] if cur.description else []
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                return {"success": True, "data": {"rows": rows, "count": len(rows)}, "error": None, "source": "sqlite_fallback", "ts": datetime.datetime.utcnow().isoformat() + "Z"}
            except Exception as e:
                return {"success": False, "data": None, "error": str(e), "source": "csv_sql_wrapper", "ts": datetime.datetime.utcnow().isoformat() + "Z"}

        # Policy overrides UI (optional)
        with st.expander("Policy overrides (optional)"):
            ov_monthly = st.text_input("monthly_fee (e.g. 29.99)", value="", key="ov_monthly")
            ov_included = st.text_input("included_minutes (e.g. 45)", value="", key="ov_included")
            ov_overage = st.text_input("overage_per_minute (e.g. 0.25)", value="", key="ov_overage")
            ov_ebike = st.text_input("ebike_surcharge (e.g. 1.0)", value="", key="ov_ebike")
            ov_unlock = st.text_input("unlock_fee (e.g. 1.0)", value="", key="ov_unlock")

        # Policy tool and calculator wrappers
        policy_tool = None
        calculator_tool = None
        if mrkl_tools is not None:
            policy_tool = getattr(mrkl_tools, "policy_retriever", None)
            calculator_tool = getattr(mrkl_tools, "calculator", None)

        # If overrides provided, create a small policy_retriever that returns snippets constructed from overrides
        def _make_override_policy_tool():
            snippets = []
            try:
                if ov_monthly.strip() != "":
                    snippets.append({"snippet": f"Monthly subscription ${ov_monthly} includes {ov_included or 0} minutes per ride.", "score": 3, "index": 0})
                if ov_overage.strip() != "":
                    snippets.append({"snippet": f"Overage: ${ov_overage} per minute after included minutes.", "score": 2, "index": 1})
                if ov_ebike.strip() != "":
                    snippets.append({"snippet": f"E-bike surcharge ${ov_ebike}.", "score": 2, "index": 2})
                if ov_unlock.strip() != "":
                    snippets.append({"snippet": f"Unlock fee ${ov_unlock}.", "score": 2, "index": 3})
            except Exception:
                pass

            def _policy_tool(url: str, k: int = 3):
                if snippets:
                    return {"success": True, "data": {"snippets": snippets, "source_url": url}, "error": None, "source": "override_policy", "ts": datetime.datetime.utcnow().isoformat() + "Z"}
                # fallback: indicate no override
                return {"success": False, "data": {}, "error": "no override", "source": "override_policy", "ts": datetime.datetime.utcnow().isoformat() + "Z"}

            return _policy_tool

        override_policy_tool = _make_override_policy_tool()

        # If override tool provides snippets, use it; otherwise fall back to mrkl_tools or None
        chosen_policy_tool = override_policy_tool if any((ov_monthly.strip(), ov_included.strip(), ov_overage.strip(), ov_ebike.strip(), ov_unlock.strip())) else policy_tool

        agent = BikeShareOptimizerAgent(csv_sql_tool=csv_sql_wrapper, policy_tool=chosen_policy_tool, calculator_tool=calculator_tool, policy_url=policy_url or "mock://policy")

        # Capture time for citation
        capture_time = datetime.datetime.utcnow().isoformat() + "Z"

        with st.spinner("Running optimizer..."):
            out = agent.run(trips_table="trips")

        # Display timeline
        st.header("Timeline")
        for entry in out.get("trace", []):
            typ = entry.get("type")
            text = entry.get("text")
            if typ == "Thought":
                st.markdown(f"**Thought:** {text}")
            elif typ == "Action":
                st.markdown(f"**Action:** {text}")
            elif typ == "Observation":
                st.markdown(f"**Observation:** {text}")
            elif typ == "Final Answer":
                st.markdown(f"**Final Answer:** {text}")

        # Results panel
        st.header("Results")
        if not out.get("success"):
            st.error(f"Agent failed: {out.get('error')}")
            return

        res = out.get("result", {})
        policy = res.get("policy", {})
        stats = res.get("stats", {})

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Decision")
            st.write(res.get("decision"))
            st.subheader("Savings")
            st.write(f"${res.get('savings')}")

        with col2:
            st.subheader("Cost Breakdown")
            st.write({"casual_cost": res.get("casual_cost"), "member_cost": res.get("member_cost")})
            st.subheader("Policy Extracted")
            st.json(policy)

        # ------------------ Monthly detailed breakdown ------------------
        st.subheader("Monthly Cost Breakdown (uploaded data)")
        # Prepare conservative defaults from policy
        monthly_fee = float(policy.get("monthly_fee", 0.0))
        single_ride_fee = float(policy.get("single_ride_fee", 0.0))
        included_minutes = float(policy.get("included_minutes", 0))
        overage_per_min = float(policy.get("overage_per_minute", 0.0))
        ebike_surcharge = float(policy.get("ebike_surcharge", 0.0))
        unlock_fee = float(policy.get("unlock_fee", 0.0))

        # Aggregate values from uploaded df (use df which is mapped and typed)
        total_rides = int(len(df))
        total_minutes = float(df["duration"].sum())
        ebike_rides = int(df.loc[df["is_ebike"] == 1].shape[0])
        ebike_minutes = float(df.loc[df["is_ebike"] == 1, "duration"].sum())
        avg_duration = total_minutes / total_rides if total_rides else 0.0

        # Per-ride overage for members: compute per-row max(duration - included_minutes, 0)
        if included_minutes > 0:
            df["member_overage_mins"] = (df["duration"] - included_minutes).clip(lower=0)
        else:
            df["member_overage_mins"] = 0.0
        total_member_overage_mins = float(df["member_overage_mins"].sum())

        # Conservative model: casual pays per-minute overage on full duration (no included minutes)
        total_casual_min_charges = total_minutes * overage_per_min

        # Casual total
        casual_total = (
            single_ride_fee * total_rides
            + unlock_fee * total_rides
            + ebike_surcharge * ebike_rides
            + total_casual_min_charges
        )

        # Member total (assume per-subscriber = 1)
        member_variable_charges = (
            total_member_overage_mins * overage_per_min
            + ebike_surcharge * ebike_rides
            + unlock_fee * total_rides
        )
        member_total = monthly_fee + member_variable_charges

        st.markdown("**Assumptions:** included minutes apply to members; casual riders pay per-minute for full duration; unlock/ebike fees apply per ride unless absent in policy.")
        st.write({
            "total_rides": total_rides,
            "total_minutes": round(total_minutes, 1),
            "avg_duration_min": round(avg_duration, 2),
            "ebike_rides": ebike_rides,
            "ebike_minutes": round(ebike_minutes, 1),
        })
        st.write("---")
        st.write({"pay_per_use_total": round(casual_total, 2), "monthly_total": round(member_total, 2)})

        # Break-even analysis (per-ride variable model)
        # compute average per-ride variable costs
        avg_casual_variable = 0.0
        if total_rides:
            avg_casual_variable = (
                single_ride_fee
                + unlock_fee
                + (total_minutes / total_rides) * overage_per_min
                + (ebike_rides / total_rides) * ebike_surcharge
            )

            avg_member_variable = (
                unlock_fee
                + (total_member_overage_mins / total_rides) * overage_per_min
                + (ebike_rides / total_rides) * ebike_surcharge
            )

            denom = avg_casual_variable - avg_member_variable
            if denom > 0:
                break_even_rides = monthly_fee / denom
            else:
                break_even_rides = float("inf")

            st.markdown("**Break-even**")
            if break_even_rides == float("inf"):
                st.write("No break-even (membership never becomes cheaper under current per-ride assumptions).")
            else:
                st.write(f"Break-even rides per month: {break_even_rides:.1f}")
                st.write(f"Actual rides this month: {total_rides}")
                st.write(f"If you ride {break_even_rides:.1f} times/month you'd be indifferent; more rides favor membership.")

        # ------------------ Weekly spend table ------------------
        st.subheader("Weekly spend (estimated)")
        # For each week compute casual and member spend using the same conservative rules
        weekly = _compute_weekly_stats(df)
        # Add weekly spend columns by grouping original df by week_start
        if "week_start" in weekly.columns and weekly.loc[0, "week_start"] != "overall":
            # compute spends per week by grouping
            def _week_spend(group):
                rides = len(group)
                mins = group["duration"].sum()
                eb_rides = int((group["is_ebike"] == 1).sum())
                # casual
                casual = single_ride_fee * rides + unlock_fee * rides + ebike_surcharge * eb_rides + mins * overage_per_min
                # member: monthly doesn't split per week here; show residual variable spend
                member_var = ((group["duration"] - included_minutes).clip(lower=0).sum()) * overage_per_min + ebike_surcharge * eb_rides + unlock_fee * rides
                return pd.Series({"casual_spend": casual, "member_variable_spend": member_var, "rides": rides, "avg_duration": (mins / rides if rides else 0), "ebike_share": (eb_rides / rides if rides else 0)})

            # Need to map week_start values back to df rows
            start_col = _find_start_column(df)
            if start_col is not None:
                df[ start_col ] = pd.to_datetime(df[start_col], errors="coerce")
                df["week_start"] = df[start_col].dt.to_period("W").apply(lambda r: r.start_time.date())
                weekly_spend = df.groupby("week_start").apply(_week_spend).reset_index()
                # Add a column for estimated member weekly cost if you want to allocate monthly fee evenly: optional
                weekly_spend["member_total_if_allocated"] = weekly_spend["member_variable_spend"] + (monthly_fee / max(len(weekly_spend), 1))
                st.dataframe(weekly_spend.rename(columns={"rides": "ride_count", "avg_duration": "avg_duration_min", "ebike_share": "ebike_share_frac"}))
            else:
                # fall back: show aggregated single-row weekly (overall)
                st.dataframe(weekly)

        # Weekly stats table
        st.subheader("Weekly Statistics")
        weekly = _compute_weekly_stats(df)
        st.dataframe(weekly)

        # Citations
        st.subheader("Citations")
        st.write("Pricing URL:", policy_url or "(none provided)")
        st.write("Capture time:", capture_time)

        # Show telemetry if present
        telemetry = res.get("telemetry") or out.get("telemetry") or []
        with st.expander("Show tool telemetry (per-step)"):
            st.write(f"Tool calls: {len(telemetry)}")
            st.json(telemetry)

        # ------------------ Per-user mode ------------------
        st.subheader("Per-user analysis (optional)")
        user_candidates = [c for c in df.columns if any(k in c.lower() for k in ("user", "member", "customer", "account"))]
        per_user = st.checkbox("Enable per-user mode (group by user id)")
        user_col = None
        if per_user:
            if not user_candidates:
                st.info("No user-like column found (look for 'user_id'/'member_id'). Per-user mode disabled.")
            else:
                user_col = st.selectbox("Select user id column", ["(none)"] + user_candidates)

        if per_user and user_col and user_col != "(none)":
            # compute per-user aggregates and per-user costs using the same policy values
            used_policy = dict(policy)
            # apply overrides if present
            try:
                if ov_monthly.strip() != "":
                    used_policy["monthly_fee"] = float(ov_monthly)
                if ov_included.strip() != "":
                    used_policy["included_minutes"] = int(float(ov_included))
                if ov_overage.strip() != "":
                    used_policy["overage_per_minute"] = float(ov_overage)
                if ov_ebike.strip() != "":
                    used_policy["ebike_surcharge"] = float(ov_ebike)
                if ov_unlock.strip() != "":
                    used_policy["unlock_fee"] = float(ov_unlock)
            except Exception:
                st.warning("Failed to parse override values; using parsed policy values instead.")

            groups = df.groupby(user_col)
            rows = []
            for uid, g in groups:
                rides = len(g)
                mins = g["duration"].sum()
                eb_rides = int((g["is_ebike"] == 1).sum())
                # casual cost per user
                casual_user = (
                    used_policy.get("single_ride_fee", 0.0) * rides
                    + used_policy.get("unlock_fee", 0.0) * rides
                    + used_policy.get("ebike_surcharge", 0.0) * eb_rides
                    + mins * used_policy.get("overage_per_minute", 0.0)
                )
                # member cost per user (monthly is per user)
                included = int(used_policy.get("included_minutes", 0))
                member_overage = max(mins - included * rides, 0.0)
                member_user = (
                    used_policy.get("monthly_fee", 0.0)
                    + member_overage * used_policy.get("overage_per_minute", 0.0)
                    + used_policy.get("ebike_surcharge", 0.0) * eb_rides
                    + used_policy.get("unlock_fee", 0.0) * rides
                )
                rows.append({"user": uid, "rides": rides, "minutes": mins, "casual_cost": round(casual_user,2), "member_cost": round(member_user,2)})

            per_user_df = pd.DataFrame(rows)
            if not per_user_df.empty:
                per_user_df["better"] = per_user_df.apply(lambda r: "member" if r["member_cost"] < r["casual_cost"] else "casual", axis=1)
                st.write("Users where membership is cheaper:")
                st.write((per_user_df["better"] == "member").sum(), "users")
                st.dataframe(per_user_df.sort_values("rides", ascending=False).head(50))

        st.success("Done — review timeline and results above.")

if __name__ == "__main__":
    main()
