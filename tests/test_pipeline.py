"""End-to-end determinism and artifact integrity tests."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

from src.run_pipeline import PROJECT_ROOT, run_full_pipeline


def test_pipeline_deterministic_reproducibility() -> None:
    """Running pipeline twice with seed=42 must produce identical metrics."""
    r1 = run_full_pipeline(seed=42, save_outputs=False)["metrics"]
    r2 = run_full_pipeline(seed=42, save_outputs=False)["metrics"]
    assert r1 == r2


def test_saved_outputs_and_figures_exist() -> None:
    """Verify outputs/metrics.json, CSV tables, and all 4 figure PNGs exist and match pipeline."""
    outputs_dir = PROJECT_ROOT / "outputs"
    metrics_path = outputs_dir / "metrics.json"
    assert metrics_path.exists()

    with open(metrics_path, "r", encoding="utf-8") as f:
        saved_metrics = json.load(f)

    fresh_metrics = run_full_pipeline(seed=42, save_outputs=False)["metrics"]
    assert saved_metrics == fresh_metrics

    for csv_name in ("iv_table.csv", "scorecard_points.csv", "drift_report.csv"):
        p = outputs_dir / csv_name
        assert p.exists() and p.stat().st_size > 100

    for fig_name in (
        "iv_ranking.png",
        "roc_ks_curves.png",
        "calibration_curve.png",
        "psi_score_drift.png",
    ):
        p = outputs_dir / "figures" / fig_name
        assert p.exists() and p.stat().st_size > 10_000


def test_streamlit_app_compiles_cleanly() -> None:
    """Verify app.py has zero syntax errors and imports cleanly."""
    app_path = PROJECT_ROOT / "app.py"
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)
    import importlib.util

    spec = importlib.util.spec_from_file_location("credit_scorecard_app", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main")


def test_readme_metrics_match_metrics_json() -> None:
    """Verify key numbers documented in README.md match outputs/metrics.json."""
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    with open(PROJECT_ROOT / "outputs" / "metrics.json", "r", encoding="utf-8") as f:
        m = json.load(f)

    for split in ("dev_train", "dev_holdout", "oot", "stressed"):
        pm = m["pd_validation"][split]
        el = m["expected_loss"][split]
        assert f"{pm['roc_auc']:.4f}" in readme_text
        assert f"{pm['gini']:.4f}" in readme_text
        assert f"{pm['ks_stat']:.4f}" in readme_text
        assert f"{pm['brier_score']:.4f}" in readme_text
        assert f"{pm['ece']:.4f}" in readme_text
        assert f"{pm['hosmer_lemeshow_pvalue']:.4f}" in readme_text
        assert f"${el['total_expected_loss']:,.2f}" in readme_text
        assert f"${el['total_realized_loss']:,.2f}" in readme_text

    dm = m["drift_monitoring"]
    assert f"{dm['psi_dev_holdout']['psi']:.6f}" in readme_text
    assert f"{dm['psi_oot']['psi']:.6f}" in readme_text
    assert f"{dm['psi_stressed']['psi']:.6f}" in readme_text
