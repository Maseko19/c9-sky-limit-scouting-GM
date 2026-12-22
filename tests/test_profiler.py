import cProfile
import io
import pstats
import time
from pathlib import Path

import pytest

from app.streamlit_app import (
    ARTIFACT_PATH,
    SUMMARY_PATH,
    load_model_bundle,
    load_rounds_table,
    load_summary,
    score_rounds,
)


def _has_local_artifacts() -> bool:
    has_data = (Path("data/c9_kills_features.parquet").exists()) or (
        Path("data/c9_kills_features.csv").exists()
    )
    return SUMMARY_PATH.exists() and ARTIFACT_PATH.exists() and has_data


@pytest.mark.skipif(
    not _has_local_artifacts(),
    reason="Requires local data/c9_kills_features.(parquet|csv) and artifacts/",
)
def test_profiler_scoring_pipeline(tmp_path: Path) -> None:
    profiler = cProfile.Profile()

    t0 = time.perf_counter()
    profiler.enable()
    summary = load_summary()
    bundle = load_model_bundle()
    rounds = load_rounds_table()
    scored = score_rounds(rounds, bundle)
    profiler.disable()
    elapsed = time.perf_counter() - t0

    assert summary["total_rounds"] > 0
    assert not scored.empty
    assert {"pred_kill_majority_prob", "abs_error"}.issubset(scored.columns)
    assert scored["pred_kill_majority_prob"].between(0.0, 1.0).all()

    buf = io.StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats("cumtime").print_stats(15)
    report = buf.getvalue()

    report_path = tmp_path / "profiler_top15.txt"
    report_path.write_text(report, encoding="utf-8")

    print(f"\nScored {len(scored)} rounds in {elapsed:.3f}s")
    print(report)