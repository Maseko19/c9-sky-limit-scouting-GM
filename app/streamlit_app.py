import json
import os
from pathlib import Path
import urllib.error
import urllib.request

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
    preprocessor = steps.get("preprocess") or steps.get("preprocessor")
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        try:
            names = list(preprocessor.get_feature_names_out())
        except Exception:
            names = None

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
            f"**Dataset Scope:** {summary['total_rounds']} rounds evaluated; "
            f"round kill-majority rate is {summary['kill_majority_rate'] * 100:.1f}%, "
            f"first-kill rate is {summary['first_kill_rate'] * 100:.1f}%, "
            f"first-death rate is {summary['first_death_rate'] * 100:.1f}%, and average "
            f"refrag/traded deaths per round is {summary['avg_traded_deaths_per_round']:.2f}."
        ),
        (
            f"**Model Reliability (Unseen Series):** `random_forest_balanced` achieves "
            f"{rf.get('roc_auc', 0):.4f} ROC-AUC and {rf.get('acc', 0):.4f} accuracy "
            f"(vs. {dummy.get('acc', 0):.4f} dummy accuracy / {dummy.get('roc_auc', 0):.4f} ROC-AUC) "
            f"using strictly early/contextual features with no end-of-round kill/trade leakage."
        ),
        (
            f"**Coaching Focus:** Prioritize opening-duel discipline (`c9_first_kill` vs. "
            f"`c9_first_death`) and refrag/traded-death spacing (`c9_traded_deaths`) "
            f"so early advantages convert into round kill control."
        ),
        (
            f"**Active Filter Slice ({scope_label}, side={active_slice['c9_side']}, "
            f"FK={active_slice['c9_first_kill']}, FD={active_slice['c9_first_death']}):** "
            f"{active_slice['rounds']} rounds selected | "
            f"actual kill-majority rate: {active_slice['actual_kill_majority_rate'] * 100:.1f}% | "
            f"mean predicted kill-majority probability: {active_slice['mean_pred_prob'] * 100:.1f}%."
        ),
    ]


def build_prompt(summary: dict, active_slice: dict) -> str:
    return (
        "You are a VALORANT esports analyst writing a concise, grounded scouting brief for Cloud9. "
        "Use ONLY the JSON numbers provided below—do not invent maps, agents, economy states, or extra metrics. "
        "Explicitly state all active filter values (series_id, c9_side, c9_first_kill, c9_first_death) "
        "whenever citing slice stats so round counts are never ambiguous. "
        "Treat c9_traded_deaths strictly as refrag/traded deaths after a Cloud9 death—never as a "
        "general trade-efficiency score. "
        "Structure your response into 3 short sections:\n"
        "1. Round Kill-Majority and Opening-Duel Tendencies\n"
        "2. Honest Interpretation of Model's Unseen-Series Accuracy and ROC-AUC\n"
        "3. Three Concrete VOD Review Priorities for Coaching\n\n"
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
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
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
    content = (message.get("content") or "").strip()
    if not content:
        content = (message.get("reasoning") or "").strip()

    if not content:
        raise RuntimeError(
            f"Model returned empty text. Raw response snippet: {str(data)[:400]}"
        )

    routed_model = data.get("model", model_name)
    return f"*Routed model: `{routed_model}`*\n\n{content}"


def main() -> None:
    st.title("Cloud9 VALORANT Round Scouting & Coaching Copilot")
    st.caption(
        "Backed by leak-free grouped validation (`series_id`), "
        "`artifacts/round_coach_rf.joblib`, and `artifacts/coaching_summary.json`."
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

    with st.expander("Leakage Audit & Feature Contract"):
        st.markdown(
            "* **Allowed model inputs (5 features):** `round_seq`, `c9_first_kill`, "
            "`c9_first_death`, `c9_side`, `has_extreme_coord`\n"
            "* **Excluded post-round / outcome columns:** `c9_kills`, `c9_deaths`, "
            "`c9_traded_deaths`, `c9_round_kill_majority`\n"
            "* **Split strategy:** `GroupShuffleSplit` grouped by `series_id` so unseen "
            "matches evaluate generalization without series leakage."
        )
        imp_df = extract_feature_importances(bundle)
        if imp_df is not None:
            st.caption("Top Random Forest Feature Importances (Leak-Free Inputs)")
            st.bar_chart(imp_df.head(10).set_index("feature")["importance"])

    st.subheader("Held-Out Test Series Benchmarks")
    benchmarks_df = (
        pd.DataFrame.from_dict(summary.get("test_metrics", {}), orient="index")
        .rename_axis("model")
        .reset_index()
    )
    st.dataframe(benchmarks_df, use_container_width=True, hide_index=True)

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
        st.info("No rounds match the selected filters. Adjust your filters to see predictions.")
        st.stop()

    scored = score_rounds(filtered, bundle)
    display_cols = [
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
    st.dataframe(scored[display_cols], use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Scored Slice (CSV)",
        data=scored[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"c9_scored_series_{selected_series}.csv",
        mime="text/csv",
    )

    st.subheader("Calibration, Probability Distribution & Model Surprises")
    ch1, ch2 = st.columns(2)
    with ch1:
        st.caption("Actual Kill-Majority Rate vs. Mean Predicted Prob by Opening Duel")
        cal_df = (
            scored.groupby("c9_first_kill", as_index=True)[
                ["c9_round_kill_majority", "pred_kill_majority_prob"]
            ]
            .mean()
            .rename(
                columns={
                    "c9_round_kill_majority": "actual_rate",
                    "pred_kill_majority_prob": "mean_pred_prob",
                }
            )
        )
        cal_df.index = cal_df.index.map({0: "No First Kill (0)", 1: "First Kill (1)"})
        st.bar_chart(cal_df)

    with ch2:
        st.caption("Predicted Kill-Majority Probability Distribution (Active Slice)")
        bins = pd.cut(scored["pred_kill_majority_prob"], bins=np.linspace(0, 1, 11))
        hist_df = bins.value_counts().sort_index().rename("rounds")
        hist_df.index = hist_df.index.astype(str)
        st.bar_chart(hist_df)

    c_rec, c_thr = st.columns(2)
    with c_rec:
        st.markdown("**First-Death Recoveries (`FD=1`, `KM=1`)**")
        rec_df = scored[
            (scored["c9_first_death"] == 1) & (scored["c9_round_kill_majority"] == 1)
        ].sort_values("pred_kill_majority_prob", ascending=True)
        if rec_df.empty:
            st.caption("None in this filter slice.")
        else:
            st.dataframe(
                rec_df[["round_seq", "c9_side", "c9_traded_deaths", "pred_kill_majority_prob"]].head(5),
                use_container_width=True,
                hide_index=True,
            )

    with c_thr:
        st.markdown("**First-Kill Drops (`FK=1`, `KM=0`)**")
        thr_df = scored[
            (scored["c9_first_kill"] == 1) & (scored["c9_round_kill_majority"] == 0)
        ].sort_values("pred_kill_majority_prob", ascending=False)
        if thr_df.empty:
            st.caption("None in this filter slice.")
        else:
            st.dataframe(
                thr_df[["round_seq", "c9_side", "c9_traded_deaths", "pred_kill_majority_prob"]].head(5),
                use_container_width=True,
                hide_index=True,
            )

    st.caption("Biggest Model Surprises (highest |actual - predicted| in active slice)")
    surprises = scored.sort_values("abs_error", ascending=False).head(5)
    st.dataframe(
        surprises[display_cols + ["abs_error"]],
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
            st.caption("Using built-in deterministic baseline (zero API calls, safe for live judging).")
            if st.button("Generate Coaching Brief"):
                for bullet in deterministic_brief(summary, active_slice):
                    st.markdown(f"* {bullet}")


if __name__ == "__main__":
    main()