import json
import os
from pathlib import Path
import urllib.error
import urllib.request

import altair as alt
from dotenv import load_dotenv
import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

PARQUET_PATH = PROJECT_ROOT / "data" / "c9_kills_features.parquet"
CSV_PATH = PROJECT_ROOT / "data" / "c9_kills_features.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "round_coach_rf.joblib"
SUMMARY_PATH = PROJECT_ROOT / "artifacts" / "coaching_summary.json"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL_SHORT_LABELS = {
    "dummy_most_frequent": "Dummy",
    "logreg_balanced": "LogReg",
    "random_forest_balanced": "RF",
    "hgb_balanced": "HGB",
    "voting_soft_3": "Voting",
}

st.set_page_config(
    page_title="Cloud9 VALORANT Scouting & Coaching Copilot",
    layout="wide",
)


@st.cache_data
def load_summary() -> dict:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing {SUMMARY_PATH}. Run src/coach.py first.")
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model_bundle() -> dict:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Missing {ARTIFACT_PATH}. Run src/coach.py first.")
    return joblib.load(ARTIFACT_PATH)


@st.cache_data
def load_rounds_table() -> pd.DataFrame:
    if PARQUET_PATH.exists():
        df = pd.read_parquet(PARQUET_PATH)
    elif CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
    else:
        raise FileNotFoundError(
            f"Missing feature dataset at {PARQUET_PATH} or {CSV_PATH}. Run src/features.py first."
        )

    c9_df = df[(df["is_c9_killer"] == True) | (df["is_c9_victim"] == True)].copy()
    c9_df["c9_kill"] = (c9_df["is_c9_killer"] == True).astype(int)
    c9_df["c9_death"] = (c9_df["is_c9_victim"] == True).astype(int)
    c9_df["c9_fk"] = (c9_df["c9_first_kill"] == True).astype(int)
    c9_df["c9_fd"] = (c9_df["c9_first_death"] == True).astype(int)
    c9_df["c9_traded_death"] = (
        (c9_df["is_c9_victim"] == True) & (c9_df["is_traded"] == True)
    ).astype(int)

    rounds = c9_df.groupby(["series_id", "game_id", "round_seq"], as_index=False).agg(
        c9_side=("c9_side", "first"),
        c9_first_kill=("c9_fk", "max"),
        c9_first_death=("c9_fd", "max"),
        has_extreme_coord=("is_extreme_coord", "max"),
        c9_traded_deaths=("c9_traded_death", "sum"),
        c9_kills=("c9_kill", "sum"),
        c9_deaths=("c9_death", "sum"),
    )
    rounds["c9_round_kill_majority"] = (rounds["c9_kills"] > rounds["c9_deaths"]).astype(int)
    return rounds


def score_rounds(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    pipeline = bundle["pipeline"]
    num_cols = bundle["num_features"]
    cat_cols = bundle["cat_features"]

    X = df[num_cols + cat_cols].copy()
    for col in cat_cols:
        X[col] = X[col].astype("string").fillna("missing")

    scored = df.copy()
    scored["pred_kill_majority_prob"] = pipeline.predict_proba(X)[:, 1]
    scored["abs_error"] = (
        scored["c9_round_kill_majority"] - scored["pred_kill_majority_prob"]
    ).abs()
    return scored


def clean_feature_name(raw: str) -> str:
    name = str(raw)
    for prefix in ("num__", "cat__", "remainder__", "passthrough__"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    if name.startswith("c9_side_"):
        name = f"side={name.removeprefix('c9_side_')}"
    if "has_extreme_coord" in name:
        name = name.replace("has_extreme_coord", "extreme_coord")
    return name


def extract_feature_importances(bundle: dict) -> pd.DataFrame | None:
    pipeline = bundle.get("pipeline")
    if pipeline is None or not hasattr(pipeline, "named_steps"):
        return None

    steps = pipeline.named_steps
    estimator = None
    for key in ("model", "clf", "classifier", "rf", "estimator"):
        if key in steps and hasattr(steps[key], "feature_importances_"):
            estimator = steps[key]
            break
    if estimator is None:
        final_step = list(steps.values())[-1]
        if hasattr(final_step, "feature_importances_"):
            estimator = final_step
    if estimator is None:
        return None

    names = None
    for key in ("preprocess", "preprocessor", "prep", "ct"):
        if key in steps and hasattr(steps[key], "get_feature_names_out"):
            try:
                names = [clean_feature_name(n) for n in steps[key].get_feature_names_out()]
                break
            except Exception:
                pass
    if names is None:
        for step in steps.values():
            if hasattr(step, "get_feature_names_out"):
                try:
                    names = [clean_feature_name(n) for n in step.get_feature_names_out()]
                    break
                except Exception:
                    continue

    importances = np.asarray(estimator.feature_importances_, dtype=float)
    if names is None or len(names) != len(importances):
        names = [f"feature_{i}" for i in range(len(importances))]

    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def deterministic_brief(summary: dict, active_slice: dict) -> list[str]:
    metrics = summary.get("test_metrics", {})
    rf = metrics.get("random_forest_balanced", {})
    dummy = metrics.get("dummy_most_frequent", {})
    scope_label = (
        "All Series"
        if active_slice["series_id"] == "All"
        else f"Series {active_slice['series_id']}"
    )

    return [
        (
            f"**Dataset Scope:** {summary['total_rounds']} rounds across held-out evaluation; "
            f"kill-majority {summary['kill_majority_rate'] * 100:.1f}%, "
            f"first-kill {summary['first_kill_rate'] * 100:.1f}%, "
            f"first-death {summary['first_death_rate'] * 100:.1f}%, "
            f"avg refrag/traded deaths {summary['avg_traded_deaths_per_round']:.2f}."
        ),
        (
            f"**Model Reliability:** `random_forest_balanced` reaches "
            f"{rf.get('roc_auc', 0):.4f} ROC-AUC and {rf.get('acc', 0):.4f} accuracy "
            f"vs. {dummy.get('acc', 0):.4f} dummy accuracy / {dummy.get('roc_auc', 0):.4f} ROC-AUC "
            f"on leak-free grouped splits."
        ),
        (
            f"**Coaching Focus:** Protect opening duels (`c9_first_kill` vs. `c9_first_death`) "
            f"and tighten refrag spacing (`c9_traded_deaths`) to convert early picks into kill control."
        ),
        (
            f"**Active Slice ({scope_label}):** {active_slice['rounds']} rounds | "
            f"actual kill-majority {active_slice['actual_kill_majority_rate'] * 100:.1f}% | "
            f"mean predicted {active_slice['mean_pred_prob'] * 100:.1f}%."
        ),
    ]


def build_prompt(summary: dict, active_slice: dict) -> str:
    return (
        "You are a VALORANT esports analyst writing a concise, grounded scouting brief for Cloud9. "
        "Use ONLY the JSON numbers provided below—do not invent maps, agents, economy states, or extra metrics. "
        "Do NOT dump raw filter key=value strings in prose; mention the slice naturally (e.g., series ID and any non-All filter). "
        "Treat c9_traded_deaths strictly as refrag/traded deaths after a Cloud9 death—never as a general trade-efficiency score. "
        "Keep strictly to these 3 numbered sections with NO extra numbered items (4, 5, 6 are forbidden):\n"
        "1. Round Kill-Majority and Opening-Duel Tendencies\n"
        "2. Honest Interpretation of Model's Unseen-Series Accuracy and ROC-AUC\n"
        "3. Three Concrete VOD Review Priorities (use nested bullets - under section 3)\n\n"
        f"GLOBAL_SUMMARY_JSON:\n{json.dumps(summary, indent=2)}\n\n"
        f"ACTIVE_SLICE_JSON:\n{json.dumps(active_slice, indent=2)}"
    )


def generate_gemini_brief(
    api_key: str,
    model_name: str,
    summary: dict,
    active_slice: dict,
) -> str:
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name.strip(),
        contents=build_prompt(summary, active_slice),
    )
    return response.text or ""


def generate_openrouter_brief(
    api_key: str,
    model_name: str,
    summary: dict,
    active_slice: dict,
) -> str:
    payload = {
        "model": model_name.strip() or "openrouter/free",
        "messages": [
            {"role": "user", "content": build_prompt(summary, active_slice)},
        ],
    }
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Cloud9 Scouting Copilot",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"OpenRouter request failed: {exc}") from exc

    if "error" in data:
        raise RuntimeError(f"OpenRouter error: {data['error']}")

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {data}")

    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip() or (message.get("reasoning") or "").strip()
    if not content:
        raise RuntimeError(f"Model returned empty text: {str(data)[:400]}")

    routed_model = data.get("model", model_name)
    return f"*Routed model: `{routed_model}`*\n\n{content}"


def main() -> None:
    st.title("Cloud9 VALORANT Round Scouting & Coaching Copilot")
    st.caption(
        "Leak-free `series_id` grouped validation · "
        "`artifacts/round_coach_rf.joblib` · `artifacts/coaching_summary.json`"
    )

    summary = load_summary()
    bundle = load_model_bundle()
    rounds = load_rounds_table()

    rf_metrics = summary.get("test_metrics", {}).get("random_forest_balanced", {})

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Rounds", f"{summary['total_rounds']}")
    k2.metric("Kill Majority Rate", f"{summary['kill_majority_rate'] * 100:.1f}%")
    k3.metric("First Kill Rate", f"{summary['first_kill_rate'] * 100:.1f}%")
    k4.metric("First Death Rate", f"{summary['first_death_rate'] * 100:.1f}%")
    k5.metric("RF Test ROC-AUC", f"{rf_metrics.get('roc_auc', 0):.4f}")

    with st.expander("Leakage Audit & Feature Contract", expanded=True):
        st.markdown(
            "* **Allowed inputs (5 features):** `round_seq`, `c9_first_kill`, `c9_first_death`, `c9_side`, `has_extreme_coord`\n"
            "* **Excluded outcome columns:** `c9_kills`, `c9_deaths`, `c9_traded_deaths`, `c9_round_kill_majority`\n"
            "* **Split:** `GroupShuffleSplit` on `series_id` (no cross-match leakage)"
        )
        imp_df = extract_feature_importances(bundle)
        if imp_df is not None:
            st.caption(
                f"Feature importances ({len(imp_df)} encoded columns from 5 logical inputs, e.g. one-hot `c9_side`)"
            )
            chart_imp = (
                alt.Chart(imp_df.head(10))
                .mark_bar()
                .encode(
                    x=alt.X("feature:N", sort="-y", axis=alt.Axis(labelAngle=-20, title=None)),
                    y=alt.Y(
                        "importance:Q",
                        scale=alt.Scale(domain=[0, float(imp_df["importance"].max()) * 1.15]),
                    ),
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
                )
                .properties(height=220)
            )
            st.altair_chart(chart_imp, use_container_width=True)

    st.subheader("Held-Out Test Series Benchmarks")
    benchmarks_df = (
        pd.DataFrame.from_dict(summary.get("test_metrics", {}), orient="index")
        .rename_axis("model")
        .reset_index()
    )
    b_col1, b_col2 = st.columns([3, 2])
    with b_col1:
        st.dataframe(benchmarks_df, use_container_width=True, hide_index=True)
    with b_col2:
        if "roc_auc" in benchmarks_df.columns:
            auc_df = benchmarks_df.copy()
            auc_df["model_short"] = auc_df["model"].map(lambda m: MODEL_SHORT_LABELS.get(m, m))
            auc_chart = (
                alt.Chart(auc_df)
                .mark_bar()
                .encode(
                    x=alt.X("model_short:N", sort="-y", axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y("roc_auc:Q", scale=alt.Scale(domain=[0, 1]), title="ROC-AUC"),
                    tooltip=["model", alt.Tooltip("roc_auc:Q", format=".4f")],
                )
                .properties(height=220)
            )
            st.altair_chart(auc_chart, use_container_width=True)

    st.subheader("Interactive Round Explorer & Probability Scorer")
    col_series, col_side, col_fk, col_fd = st.columns(4)

    with col_series:
        series_options = ["All"] + [int(s) for s in sorted(rounds["series_id"].unique())]
        selected_series = st.selectbox("Series ID", series_options)

    with col_side:
        side_options = ["All"] + sorted(rounds["c9_side"].dropna().unique().tolist())
        selected_side = st.selectbox("C9 Side", side_options)

    with col_fk:
        selected_fk = st.selectbox("C9 First Kill", ["All", "Yes (1)", "No (0)"])

    with col_fd:
        selected_fd = st.selectbox("C9 First Death", ["All", "Yes (1)", "No (0)"])

    filtered = rounds.copy()
    if selected_series != "All":
        filtered = filtered[filtered["series_id"] == selected_series]
    if selected_side != "All":
        filtered = filtered[filtered["c9_side"] == selected_side]
    if selected_fk != "All":
        filtered = filtered[filtered["c9_first_kill"] == (1 if selected_fk == "Yes (1)" else 0)]
    if selected_fd != "All":
        filtered = filtered[filtered["c9_first_death"] == (1 if selected_fd == "Yes (1)" else 0)]

    if filtered.empty:
        st.info("No rounds match the selected filters.")
        st.stop()

    scored = score_rounds(filtered, bundle)
    scored_display = scored.copy()
    scored_display["game_short"] = scored_display["game_id"].astype(str).str.slice(0, 8) + "…"

    display_cols = [
        "series_id",
        "game_short",
        "round_seq",
        "c9_side",
        "c9_first_kill",
        "c9_first_death",
        "c9_traded_deaths",
        "c9_round_kill_majority",
        "pred_kill_majority_prob",
    ]
    export_cols = [
        "series_id",
        "game_id",
        "round_seq",
        "c9_side",
        "c9_first_kill",
        "c9_first_death",
        "c9_traded_deaths",
        "c9_round_kill_majority",
        "pred_kill_majority_prob",
    ]

    st.caption(
        f"Slice Summary — Rounds: {len(scored)} | "
        f"FK: {scored['c9_first_kill'].mean() * 100:.1f}% | "
        f"FD: {scored['c9_first_death'].mean() * 100:.1f}% | "
        f"Avg Traded Deaths: {scored['c9_traded_deaths'].mean():.2f} | "
        f"Actual KM: {scored['c9_round_kill_majority'].mean() * 100:.1f}% | "
        f"Mean Pred: {scored['pred_kill_majority_prob'].mean() * 100:.1f}%"
    )

    st.dataframe(
        scored_display[display_cols].round({"pred_kill_majority_prob": 3}),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download Scored Slice (CSV)",
        data=scored[export_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"c9_scored_series_{selected_series}.csv",
        mime="text/csv",
    )

    st.subheader("Calibration, Probability Distribution & Model Surprises")
    ch1, ch2 = st.columns(2)

    with ch1:
        st.caption("Actual Kill-Majority vs. Mean Predicted Prob (Grouped, 0–1)")
        cal_df = (
            scored.groupby("c9_first_kill", as_index=False)[
                ["c9_round_kill_majority", "pred_kill_majority_prob"]
            ]
            .mean()
            .assign(duel=lambda d: d["c9_first_kill"].map({0: "No First Kill", 1: "First Kill"}))
            .melt(
                id_vars="duel",
                value_vars=["c9_round_kill_majority", "pred_kill_majority_prob"],
                var_name="metric",
                value_name="rate",
            )
        )
        cal_chart = (
            alt.Chart(cal_df)
            .mark_bar()
            .encode(
                x=alt.X("metric:N", axis=None),
                y=alt.Y("rate:Q", scale=alt.Scale(domain=[0, 1]), title="Rate / Probability"),
                color="metric:N",
                column=alt.Column("duel:N", header=alt.Header(title=None)),
                tooltip=["duel", "metric", alt.Tooltip("rate:Q", format=".3f")],
            )
            .properties(width=140, height=220)
        )
        st.altair_chart(cal_chart)

    with ch2:
        st.caption("Predicted Kill-Majority Probability Distribution (Floor = 0)")
        bin_edges = np.linspace(0, 1, 11)
        bins = pd.cut(scored["pred_kill_majority_prob"], bins=bin_edges, include_lowest=True)
        hist_df = (
            bins.value_counts()
            .sort_index()
            .rename_axis("bin")
            .reset_index(name="rounds")
        )
        hist_df["bin"] = hist_df["bin"].astype(str)
        if not hist_df.empty:
            hist_df.loc[hist_df.index[0], "bin"] = "[0.0, 0.1]"
        hist_chart = (
            alt.Chart(hist_df)
            .mark_bar()
            .encode(
                x=alt.X("bin:N", sort=None, axis=alt.Axis(labelAngle=-35, title=None)),
                y=alt.Y(
                    "rounds:Q",
                    scale=alt.Scale(domain=[0, max(1, int(hist_df["rounds"].max()) + 2)]),
                    title="Rounds",
                ),
                tooltip=["bin", "rounds"],
            )
            .properties(height=220)
        )
        st.altair_chart(hist_chart, use_container_width=True)

    c_rec, c_thr = st.columns(2)
    with c_rec:
        st.markdown("**First-Death Recoveries (`FD=1`, `KM=1`)**")
        rec_df = (
            scored[(scored["c9_first_death"] == 1) & (scored["c9_round_kill_majority"] == 1)]
            .sort_values("pred_kill_majority_prob", ascending=True)
            .copy()
        )
        if rec_df.empty:
            st.caption("None in this filter slice.")
        else:
            rec_df["game_short"] = rec_df["game_id"].astype(str).str.slice(0, 8) + "…"
            st.dataframe(
                rec_df[
                    ["game_short", "round_seq", "c9_side", "c9_traded_deaths", "pred_kill_majority_prob"]
                ]
                .head(5)
                .round({"pred_kill_majority_prob": 3}),
                use_container_width=True,
                hide_index=True,
            )

    with c_thr:
        st.markdown("**First-Kill Drops (`FK=1`, `KM=0`)**")
        thr_df = (
            scored[(scored["c9_first_kill"] == 1) & (scored["c9_round_kill_majority"] == 0)]
            .sort_values("pred_kill_majority_prob", ascending=False)
            .copy()
        )
        if thr_df.empty:
            st.caption("None in this filter slice.")
        else:
            thr_df["game_short"] = thr_df["game_id"].astype(str).str.slice(0, 8) + "…"
            st.dataframe(
                thr_df[
                    ["game_short", "round_seq", "c9_side", "c9_traded_deaths", "pred_kill_majority_prob"]
                ]
                .head(5)
                .round({"pred_kill_majority_prob": 3}),
                use_container_width=True,
                hide_index=True,
            )

    st.caption("Biggest Model Surprises (highest |actual - predicted| in active slice)")
    surprises = scored.sort_values("abs_error", ascending=False).head(5).copy()
    surprises["game_short"] = surprises["game_id"].astype(str).str.slice(0, 8) + "…"
    st.dataframe(
        surprises[display_cols + ["abs_error"]].round(
            {"pred_kill_majority_prob": 3, "abs_error": 3}
        ),
        use_container_width=True,
        hide_index=True,
    )

    active_slice = {
        "series_id": selected_series,
        "c9_side": selected_side,
        "c9_first_kill": selected_fk,
        "c9_first_death": selected_fd,
        "rounds": int(len(scored)),
        "actual_kill_majority_rate": round(float(scored["c9_round_kill_majority"].mean()), 4),
        "mean_pred_prob": round(float(scored["pred_kill_majority_prob"].mean()), 4),
        "first_kill_rate": round(float(scored["c9_first_kill"].mean()), 4),
        "first_death_rate": round(float(scored["c9_first_death"].mean()), 4),
        "avg_traded_deaths_per_round": round(float(scored["c9_traded_deaths"].mean()), 4),
    }

    st.header("Coaching Brief Generator")
    st.subheader("Grounded Scouting Brief (Deterministic Baseline)")
    for bullet in deterministic_brief(summary, active_slice):
        st.markdown(f"* {bullet}")

    with st.expander("Generate AI Coaching Brief (Multi-Provider)", expanded=True):
        provider = st.selectbox(
            "Provider / Agent",
            ["Gemini (AI Studio)", "OpenRouter Free", "Offline Deterministic"],
        )

        if provider == "Gemini (AI Studio)":
            model_name = st.text_input("Gemini Model", value="gemini-3.5-flash-lite")
            env_key = os.getenv("GEMINI_API_KEY", "").strip()
            api_key = env_key or st.text_input("Gemini API Key (fallback)", type="password")

            if st.button("Generate Coaching Brief"):
                if not api_key:
                    st.warning("Set GEMINI_API_KEY in .env or enter a key above.")
                else:
                    try:
                        with st.spinner("Calling Gemini..."):
                            st.markdown(
                                generate_gemini_brief(api_key, model_name, summary, active_slice)
                            )
                    except Exception as exc:
                        st.error(f"Gemini call failed: {exc}")

        elif provider == "OpenRouter Free":
            model_name = st.text_input("OpenRouter Model", value="openrouter/free")
            env_key = os.getenv("OPENROUTER_API_KEY", "").strip()
            api_key = env_key or st.text_input("OpenRouter API Key (fallback)", type="password")

            if st.button("Generate Coaching Brief"):
                if not api_key:
                    st.warning("Set OPENROUTER_API_KEY in .env or enter a key above.")
                else:
                    try:
                        with st.spinner("Calling OpenRouter..."):
                            st.markdown(
                                generate_openrouter_brief(api_key, model_name, summary, active_slice)
                            )
                    except Exception as exc:
                        st.error(f"OpenRouter call failed: {exc}")

        else:
            st.caption("Deterministic baseline is already displayed above (zero API calls).")
            if st.button("Refresh Deterministic Brief"):
                st.rerun()


if __name__ == "__main__":
    main()