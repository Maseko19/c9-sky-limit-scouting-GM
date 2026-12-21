# Cloud9 VALORANT Round Scouting & Coaching Copilot

Leak-free round-level scouting and coaching copilot built for the Cloud9 / JetBrains Air hackathon (`Maseko19/c9-sky-limit-scouting-GM`). It pairs a `series_id`-grouped machine learning pipeline with an interactive Streamlit dashboard and multi-provider coaching briefs (**Gemini**, **OpenRouter Free**, and **Offline Deterministic**).

## Problem & Approach

- **Target:** Predict `c9_round_kill_majority` (whether Cloud9 finishes a round with more kills than deaths) from pre-outcome/contextual round signals.
- **Leakage Audit & Feature Contract:**
  - **Allowed inputs (5 features):** `round_seq`, `c9_first_kill`, `c9_first_death`, `c9_side`, `has_extreme_coord`.
  - **Excluded post-round / outcome columns:** `c9_kills`, `c9_deaths`, `c9_traded_deaths` (refrag/traded deaths after a Cloud9 death), and `c9_round_kill_majority`.
  - **Validation split:** `GroupShuffleSplit` grouped by `series_id` across 19 series (960 total rounds; 48.5% kill-majority rate, 49.1% first-kill rate, 50.9% first-death rate, 0.91 avg traded deaths/round) so unseen matches evaluate true generalization.

## Held-Out Test Series Benchmarks

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dummy_most_frequent` | 0.5291 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| `logreg_balanced` | 0.6893 | 0.6737 | 0.6598 | 0.6667 | 0.6664 |
| `random_forest_balanced` | 0.6893 | 0.6737 | 0.6598 | 0.6667 | 0.6919 |
| `hgb_balanced` | 0.6602 | 0.6517 | 0.5979 | 0.6237 | 0.6833 |
| `voting_soft_3` | 0.6893 | 0.6737 | 0.6598 | 0.6667 | 0.6826 |

## Setup

1. Create a `.env` file in the project root (ignored by Git):

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   OPENROUTER_API_KEY=your_openrouter_api_key