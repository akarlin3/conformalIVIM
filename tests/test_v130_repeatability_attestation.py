"""Deterministic v1.3.0 tests for scan-rescan repeatability, precision-coverage counterexample,
AuditAttestation cryptographic provenance, volumetric prediction, and optional IVIMBench canonical DRO bridge.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from conformal_ivim import (
    AuditAttestation,
    RepeatabilityScaleReport,
    evaluate_scan_rescan_scale,
    fit_predict_volume,
    generate_cohort,
    resolve_clinical_b,
    run_audit,
    run_precision_coverage_counterexample,
    simulate_ivim_signal,
)
from conformal_ivim.cli import main


def test_v130_mit_license_isolation() -> None:
    pyproject_text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.4.0"' in pyproject_text
    assert "sextant-core" not in pyproject_text
    assert "sextant-ivim" not in pyproject_text
    assert "sextant_core" not in pyproject_text


def test_audit_attestation_cryptographic_provenance() -> None:
    rep1 = run_audit(seed=42)
    rep2 = run_audit(seed=42)
    rep_diff = run_audit(seed=43)

    assert isinstance(rep1.attestation, AuditAttestation)
    assert rep1.attestation == rep2.attestation
    assert len(rep1.attestation.input_sha256) == 64
    assert len(rep1.attestation.report_sha256) == 64
    assert rep1.attestation.input_sha256 != rep_diff.attestation.input_sha256
    assert rep1.attestation.report_sha256 != rep_diff.attestation.report_sha256
    assert set(rep1.attestation.platform_fingerprint.keys()) == {"python", "numpy", "scipy"}


@pytest.mark.parametrize("schedule_name", ["osipi", "tcga_lihc", "acrin_6698"])
@pytest.mark.parametrize(
    "family",
    ["biexp", "dispersion_gamma", "dispersion_lognormal", "stretched", "triexp"],
)
def test_canonical_dro_bridge_and_standalone_fallback(
    monkeypatch: pytest.MonkeyPatch,
    schedule_name: str,
    family: str,
) -> None:
    d_arr = np.array([0.9e-3, 1.4e-3, 1.8e-3])
    ds_arr = np.array([18.0e-3, 35.0e-3, 60.0e-3])
    f_arr = np.array([0.10, 0.22, 0.32])

    b_canon = resolve_clinical_b(schedule_name, use_canonical_dro=True)
    sig_canon = simulate_ivim_signal(
        schedule_name,
        D=d_arr,
        Dstar=ds_arr,
        f=f_arr,
        snr=None,
        use_canonical_dro=True,
        family=family,
    )
    assert sig_canon.shape == (3, b_canon.size)
    assert np.all(np.isfinite(sig_canon))

    # Force standalone fallback as if ivimbench were uninstalled
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    b_fb = resolve_clinical_b(schedule_name, use_canonical_dro=True)
    sig_fb = simulate_ivim_signal(
        schedule_name,
        D=d_arr,
        Dstar=ds_arr,
        f=f_arr,
        snr=None,
        use_canonical_dro=True,
        family=family,
    )
    assert np.allclose(b_canon, b_fb)
    assert np.allclose(sig_canon, sig_fb, rtol=1e-5, atol=1e-6)


def test_generate_cohort_canonical_dro_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    c1 = generate_cohort(
        n_train=24,
        n_cal=16,
        n_test=16,
        b="osipi",
        seed=42,
        use_canonical_dro=True,
        family="dispersion_gamma",
        organ="liver",
    )
    assert c1.signals["train"].shape == (24, 12)
    assert c1.params["cal"].shape == (16, 3)

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    c2 = generate_cohort(
        n_train=24,
        n_cal=16,
        n_test=16,
        b="osipi",
        seed=42,
        use_canonical_dro=True,
        family="dispersion_gamma",
        organ="liver",
    )
    assert c2.signals["train"].shape == (24, 12)
    assert c2.params["test"].shape == (16, 3)


def test_scan_rescan_repeatability_scale_and_bca_ci() -> None:
    rng = np.random.Generator(np.random.PCG64(42))
    n = 320
    theta_true = rng.uniform(0.7e-3, 2.0e-3, size=(n, 3))
    local_scale = np.linspace(0.5, 2.2, n)[:, None] * np.array([[8e-5, 4e-3, 0.025]])
    scan1 = theta_true + rng.normal(0.0, local_scale)
    scan2 = theta_true + rng.normal(0.0, local_scale)
    lo = scan1 - 1.645 * local_scale
    hi = scan1 + 1.645 * local_scale

    rep1 = evaluate_scan_rescan_scale((lo, hi), scan1, scan2, seed=42, n_boot=250)
    rep2 = evaluate_scan_rescan_scale({"lower": lo, "upper": hi}, scan1, scan2, seed=42, n_boot=250)
    rep3 = evaluate_scan_rescan_scale(scan1, scan2, (lo, hi), seed=42, n_boot=250)

    assert isinstance(rep1, RepeatabilityScaleReport)
    assert rep1.to_dict() == rep2.to_dict() == rep3.to_dict()
    assert 0.65 <= rep1.repeatability_coverage <= 0.85
    ci_lo, ci_hi = rep1.repeatability_coverage_bca_ci
    assert ci_lo <= rep1.repeatability_coverage <= ci_hi
    assert rep1.sigma_repeat_over_width > 0.0
    assert rep1.spearman_r > 0.25
    assert set(rep1.per_parameter.keys()) == {"D", "Dstar", "f"}


def test_precision_coverage_counterexample_and_cli(capsys: pytest.CaptureFixture[str]) -> None:
    res = run_precision_coverage_counterexample(n_voxels=1000, seed=42)
    assert res["counterexample_verified"] is True
    assert res["empirical_truth_coverage"] >= 0.86
    assert res["repeatability_coverage_deficit"] >= 0.08
    assert res["empirical_scan_rescan_coverage"] < res["empirical_truth_coverage"]

    rc = main(["repeatability-check", "--n-voxels", "600", "--seed", "42", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counterexample_verified"] is True
    assert "repeatability_report" in payload


def test_fit_predict_volume_numpy_masked() -> None:
    b = np.array([0.0, 20.0, 50.0, 150.0, 400.0, 800.0])
    sig_1d = simulate_ivim_signal(b, D=1.1e-3, Dstar=30.0e-3, f=0.18, snr=40.0, seed=7)
    dwi = np.broadcast_to(sig_1d, (3, 3, 2, b.size)).copy()
    mask = np.ones((3, 3, 2), dtype=bool)
    mask[0, 0, 0] = False

    out = fit_predict_volume(dwi, bvals=b, mask=mask, method="cqr", alpha=0.10, n_train=80, n_cal=80, seed=42)
    assert out["D"].shape == (3, 3, 2)
    assert np.isnan(out["D"][0, 0, 0])
    assert out["n_voxels_fitted"] == 17
    assert np.all(out["upper"][mask] >= out["lower"][mask])


def test_repeatability_input_validation() -> None:
    """Verify issue #24: validate confidence, alpha, n_boot, snr, and param_names length."""
    from conformal_ivim import bca_bootstrap_ci

    samples = np.arange(20.0)
    for bad_conf in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="confidence"):
            bca_bootstrap_ci(samples, np.mean, confidence=bad_conf)
    with pytest.raises(ValueError, match="n_boot"):
        bca_bootstrap_ci(samples, np.mean, n_boot=0)

    s1 = np.arange(10.0)
    s2 = s1 + 0.1
    lo = s1 - 0.5
    hi = s1 + 0.5
    with pytest.raises(ValueError, match="alpha"):
        evaluate_scan_rescan_scale((lo, hi), s1, s2, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        evaluate_scan_rescan_scale((lo, hi), s1, s2, alpha=1.0)
    with pytest.raises(ValueError, match="n_boot"):
        evaluate_scan_rescan_scale((lo, hi), s1, s2, n_boot=0)
    with pytest.raises(ValueError, match="param_names"):
        evaluate_scan_rescan_scale((lo, hi), s1, s2, param_names=("D", "Dstar"))

    with pytest.raises(ValueError, match="alpha"):
        run_precision_coverage_counterexample(n_voxels=30, alpha=1.0)
    with pytest.raises(ValueError, match="snr"):
        run_precision_coverage_counterexample(n_voxels=30, snr=0.0)
    with pytest.raises(ValueError, match="snr"):
        run_precision_coverage_counterexample(n_voxels=30, snr=float("nan"))


def test_fit_predict_volume_mask_and_signal_normalization() -> None:
    """Verify issue #8: NaN/negative mask voxels are excluded and external splits share b0 scaling."""
    b = np.array([0.0, 20.0, 50.0, 150.0, 400.0, 800.0])
    rng = np.random.Generator(np.random.PCG64(7))
    d_c = rng.uniform(0.5e-3, 2.5e-3, size=40)
    ds_c = rng.uniform(10.0e-3, 80.0e-3, size=40)
    f_c = rng.uniform(0.05, 0.35, size=40)
    cal_params = np.column_stack([d_c, ds_c, f_c])
    cal_unit = simulate_ivim_signal(b, D=d_c, Dstar=ds_c, f=f_c, snr=40.0, rng=rng)

    d_t = rng.uniform(0.5e-3, 2.5e-3, size=50)
    ds_t = rng.uniform(10.0e-3, 80.0e-3, size=50)
    f_t = rng.uniform(0.05, 0.35, size=50)
    train_params = np.column_stack([d_t, ds_t, f_t])
    train_unit = simulate_ivim_signal(b, D=d_t, Dstar=ds_t, f=f_t, snr=40.0, rng=rng)

    test_sig = simulate_ivim_signal(b, D=1.1e-3, Dstar=30.0e-3, f=0.18, snr=40.0, rng=rng)
    dwi = np.broadcast_to(test_sig, (2, 2, 1, b.size)).copy()
    mask = np.array([[[np.nan], [-1.0]], [[0.0], [1.0]]], dtype=np.float64)

    out_split_unit = fit_predict_volume(
        dwi, b, mask=mask, method="split", cal_signals=cal_unit, cal_params=cal_params, seed=42
    )
    assert out_split_unit["n_voxels_fitted"] == 1
    assert np.isnan(out_split_unit["D"][0, 0, 0])
    assert np.isnan(out_split_unit["D"][0, 1, 0])
    assert np.isnan(out_split_unit["D"][1, 0, 0])
    assert np.isfinite(out_split_unit["D"][1, 1, 0])

    s0_scale = 512.0
    out_split_scaled = fit_predict_volume(
        dwi * s0_scale,
        b,
        mask=mask,
        method="split",
        cal_signals=cal_unit * s0_scale,
        cal_params=cal_params,
        seed=42,
    )
    np.testing.assert_allclose(out_split_scaled["lower"], out_split_unit["lower"], rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out_split_scaled["upper"], out_split_unit["upper"], rtol=1e-10, atol=1e-12, equal_nan=True)

    out_cqr_unit = fit_predict_volume(
        dwi,
        b,
        mask=mask,
        method="cqr",
        cal_signals=cal_unit,
        cal_params=cal_params,
        train_signals=train_unit,
        train_params=train_params,
        seed=42,
    )
    out_cqr_scaled = fit_predict_volume(
        dwi * s0_scale,
        b,
        mask=mask,
        method="cqr",
        cal_signals=cal_unit * s0_scale,
        cal_params=cal_params,
        train_signals=train_unit * s0_scale,
        train_params=train_params,
        seed=42,
    )
    np.testing.assert_allclose(out_cqr_scaled["lower"], out_cqr_unit["lower"], rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(out_cqr_scaled["upper"], out_cqr_unit["upper"], rtol=1e-10, atol=1e-12, equal_nan=True)

