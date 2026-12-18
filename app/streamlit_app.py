import json
import os
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
SUMMARY_PATH = PROJECT_ROOT / "artifacts" / "coaching_summary.json"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "round_coach_rf.joblib"
PARQUET_PATH = PROJECT_ROOT / "data" / "c9_kills_features.parquet"
CSV_PATH = PROJECT_ROOT / "data" / "c9_kills_features.csv"

st.set_page_config(page_title="Cloud9 VALORANT Scouting & Coach", layout="wide")


@st.cache_data
def load_summary(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run src/coach.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_model_bundle(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run src/run_pipeline.py first.")
    return joblib.load(path)


@st.cache_data
def load_kills_df(parquet_path: Path, csv_path: Path) -> pd.DataFrame | None:
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


def build_rounds_from_kills(df: pd.DataFrame) -> pd.DataFrame:
    c9_df = df[(df["is_c9_killer"] == True) | (df["is_c9_victim"] == True)].copy()
    c9_df["c9_kill"] = (c9_df["is_c9_killer"] == True).astype(int)
    c9_df["c9_death"] = (c9_df["is_c9_victim"] == True).astype(int)
    c9_df["c9_fk"] = (c9_df["c9_first_kill"] == True).astype(int)
    c9_df["c9_fd"] = (c9_df["c9_first_death"] == True).astype(int)
    c9_df["c9_traded_death"] = (
        (c9_df["is_c9_victim"] == True) & (c9_df["is_traded"] == True)
    ).astype(int)

    rounds = (
        c9_df.groupby(["series_id", "game_id", "round_seq"], as_index=False)
        .agg(
            c9_side=("c9_side", "first"),
            c9_first_kill=("c9_fk", "max"),
            c9_first_death=("c9_fd", "max"),
            has_extreme_coord=("is_extreme_coord", "max"),
            c9_traded_deaths=("c9_traded_death", "sum"),
            c9_kills=("c9_kill", "sum"),
            c9_deaths=("c9_death", "sum"),
        )
    )
    rounds["c9_round_kill_majority"] = (rounds["c9_kills"] > rounds["c9_deaths"]).astype(int)
    return rounds


def deterministic_brief(summary: dict, subset_df: pd.DataFrame | None = None) -> str:
    metrics = summary.get("test_metrics", {})
    rf = metrics.get("random_forest_balanced", {})
    dummy = metrics.get("dummy_most_frequent", {})

    lines = [
        "### Grounded Scouting Brief (Deterministic Baseline)",
        f"- **Dataset Scope:** {summary.get('total_rounds', 'N/A')} rounds evaluated; "
        f"round kill-majority rate is **{summary.get('kill_majority_rate', 0):.1%}**, "
        f"first-kill rate is **{summary.get('first_kill_rate', 0):.1%}**, "
        f"first-death rate is **{summary.get('first_death_rate', 0):.1%}**, "
        f"and average traded deaths per round is **{summary.get('avg_traded_deaths_per_round', 0):.2f}**.",
        f"- **Model Reliability (Unseen Series):** `random_forest_balanced` achieves "
        f"**{rf.get('roc_auc', 0):.4f} ROC-AUC** and **{rf.get('acc', 0):.4f} accuracy** "
        f"(vs. `{dummy.get('acc', 0):.4f}` dummy accuracy / `{dummy.get('roc_auc', 0):.4f}` ROC-AUC) "
        "using strictly early/contextual features with no end-of-round kill/trade leakage.",
        "- **Coaching Focus:** Prioritize opening-duel discipline (`c9_first_kill` vs. `c9_first_death`) "
        "and clean refrag spacing on traded deaths (`c9_traded_deaths`) so early advantages convert into round kill control.",
    ]

    if subset_df is not None and not subset_df.empty:
        lines.append(
            f"- **Active Filter Slice:** **{len(subset_df)}** rounds selected | "
            f"actual kill-majority rate: **{subset_df['c9_round_kill_majority'].mean():.1%}** | "
            f"mean predicted kill-majority probability: **{subset_df['pred_kill_majority_prob'].mean():.1%}**."
        )
    return "\n".join(lines)


def generate_gemini_brief(payload: dict, api_key: str, model_name: str) -> str:
    from google import genai  # type: ignore

    client = genai.Client(api_key=api_key)
    prompt = (
        "You are a VALORANT performance and tactical analyst reviewing Cloud9 (VCT Americas) data.\n"
        "Use ONLY the numbers in the JSON payload below. Do not invent statistics or assume unseen maps/agents.\n"
        "Provide:\n"
        "1. A concise assessment of round kill-majority and opening-duel tendencies.\n"
        "2. How to interpret the model's unseen-series accuracy and ROC-AUC honestly.\n"
        "3. Three concrete VOD review priorities for coaching.\n\n"
        f"JSON PAYLOAD:\n{json.dumps(payload, indent=2)}"
    )
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text or "No response text returned."


def main() -> None:
    st.title("Cloud9 VALORANT Round Scouting & Coaching Copilot")
    st.caption(
        "Backed by leak-free grouped validation (`series_id`), `artifacts/round_coach_rf.joblib`, "
        "and `artifacts/coaching_summary.json`."
    )

    try:
        summary = load_summary(SUMMARY_PATH)
        bundle = load_model_bundle(MODEL_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    metrics = summary.get("test_metrics", {})
    rf_m = metrics.get("random_forest_balanced", {})

    # Top KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Rounds", summary.get("total_rounds", 0))
    c2.metric("Kill Majority Rate", f"{summary.get('kill_majority_rate', 0):.1%}")
    c3.metric("First Kill Rate", f"{summary.get('first_kill_rate', 0):.1%}")
    c4.metric("First Death Rate", f"{summary.get('first_death_rate', 0):.1%}")
    c5.metric("RF Test ROC-AUC", f"{rf_m.get('roc_auc', 0):.4f}")

    # Model benchmark table
    st.subheader("Held-Out Test Series Benchmarks")
    if metrics:
        bench_df = pd.DataFrame.from_dict(metrics, orient="index")
        bench_df.index.name = "model"
        st.dataframe(bench_df, use_container_width=True)

    # Interactive round scorer if kills dataset is present
    kills_df = load_kills_df(PARQUET_PATH, CSV_PATH)
    scored_rounds: pd.DataFrame | None = None

    if kills_df is not None:
        st.subheader("Interactive Round Explorer & Probability Scorer")
        rounds_df = build_rounds_from_kills(kills_df)

        feat_cols = bundle["num_features"] + bundle["cat_features"]
        X_score = rounds_df[feat_cols].copy()
        for col in bundle["cat_features"]:
            X_score[col] = X_score[col].astype("string").fillna("missing")

        rounds_df["pred_kill_majority_prob"] = bundle["pipeline"].predict_proba(X_score)[:, 1]
        rounds_df["pred_kill_majority"] = (rounds_df["pred_kill_majority_prob"] >= 0.5).astype(int)

        f1, f2, f3 = st.columns(3)
        sides = ["All"] + sorted(rounds_df["c9_side"].dropna().astype(str).unique().tolist())
        selected_side = f1.selectbox("C9 Side", sides)
        fk_filter = f2.selectbox("C9 First Kill", ["All", "Yes (1)", "No (0)"])
        fd_filter = f3.selectbox("C9 First Death", ["All", "Yes (1)", "No (0)"])

        filtered = rounds_df.copy()
        if selected_side != "All":
            filtered = filtered[filtered["c9_side"].astype(str) == selected_side]
        if fk_filter == "Yes (1)":
            filtered = filtered[filtered["c9_first_kill"] == 1]
        elif fk_filter == "No (0)":
            filtered = filtered[filtered["c9_first_kill"] == 0]
        if fd_filter == "Yes (1)":
            filtered = filtered[filtered["c9_first_death"] == 1]
        elif fd_filter == "No (0)":
            filtered = filtered[filtered["c9_first_death"] == 0]

        scored_rounds = filtered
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
        st.dataframe(filtered[display_cols].head(100), use_container_width=True)

    # Coaching brief section (Deterministic + Optional Gemini)
    st.subheader("Coaching Brief Generator")
    st.markdown(deterministic_brief(summary, scored_rounds))

    with st.expander("Optional: Generate AI Coaching Brief via Cloud Gemini API"):
        api_key = os.getenv("GEMINI_API_KEY", "").strip() or st.text_input(
            "Gemini API Key (or set GEMINI_API_KEY env var)", type="password"
        )
        model_name = st.text_input("Gemini Model", value="gemini-3.5-flash-lite")

        if st.button("Generate Gemini Coaching Brief"):
            if not api_key:
                st.warning("Enter a Gemini API key or set `GEMINI_API_KEY` first.")
            else:
                llm_payload = {
                    "summary": summary,
                    "active_slice_stats": (
                        {
                            "rows": int(len(scored_rounds)),
                            "actual_kill_majority_rate": round(
                                float(scored_rounds["c9_round_kill_majority"].mean()), 4
                            ),
                            "mean_predicted_prob": round(
                                float(scored_rounds["pred_kill_majority_prob"].mean()), 4
                            ),
                        }
                        if scored_rounds is not None and not scored_rounds.empty
                        else None
                    ),
                }
                try:
                    with st.spinner("Generating coaching brief..."):
                        ai_text = generate_gemini_brief(llm_payload, api_key, model_name)
                    st.markdown(ai_text)
                except Exception as exc:
                    st.error(f"Gemini call failed: {exc}")


if __name__ == "__main__":
    main()