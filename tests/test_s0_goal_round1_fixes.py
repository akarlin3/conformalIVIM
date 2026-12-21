"""Regression tests for Round 1 S0/P0 audit fixes in conformalIVIM."""
from __future__ import annotations

import numpy as np
import pytest

from conformal_ivim.estimators import fit_nlls, fit_varpro_2d_batch
from conformal_ivim.forward import crlb_optimal_scheme
from conformal_ivim.monitor import DeploymentValidityMonitor
from conformal_ivim.ood import VoxelOODDetector


def test_ci_01_crlb_optimal_scheme_no_none_type_error() -> None:
    bvals = crlb_optimal_scheme(n_b=6, seed=0)
    assert len(bvals) == 6
    assert np.all(np.isfinite(bvals))


def test_ci_02_fit_nlls_zero_negative_nan_signals() -> None:
    b = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    zero_res = fit_nlls(np.zeros_like(b), b, return_s0=True)
    assert zero_res["S0"] == 0.0
    neg_res = fit_nlls(-np.ones_like(b), b, return_s0=True)
    assert neg_res["S0"] == 0.0
    nan_sig = np.ones_like(b)
    nan_sig[2] = np.nan
    nan_res = fit_nlls(nan_sig, b, return_s0=True)
    assert np.isnan(nan_res["D"])


def test_ci_03_ood_detector_handles_nonfinite_rows_and_small_cal() -> None:
    b = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    rng = np.random.default_rng(42)
    cal = np.array(
        [
            0.2 * np.exp(-b * 0.02) + 0.8 * np.exp(-b * 0.001) + rng.normal(0, 0.01, b.size)
            for _ in range(12)
        ]
    )
    det = VoxelOODDetector().fit(cal, b=b)
    test_sig = cal[:2].copy()
    test_sig[0, 1] = np.nan
    scores = det.score_voxels(test_sig)[0]
    assert scores.shape[0] == 2

    with pytest.raises(ValueError, match="at least 2"):
        VoxelOODDetector().fit(cal[:1], b=b)


def test_ci_05_fit_varpro_2d_batch_no_high_b_no_nan() -> None:
    b_flat = np.array([0.0, 20.0, 50.0, 100.0, 0.0, 20.0, 50.0, 100.0])
    te_flat = np.array([60.0, 60.0, 60.0, 60.0, 90.0, 90.0, 90.0, 90.0])
    sigs = np.array([np.exp(-b_flat * 0.002 - te_flat / 80.0)])
    theta, s0, sigma, snr = fit_varpro_2d_batch(sigs, b_flat, te_flat)
    assert np.all(np.isfinite(theta))
    assert np.all(np.isfinite(s0))


def test_ci_07_shift_monitor_requires_two_samples() -> None:
    b = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    one_row = (0.2 * np.exp(-b * 0.02) + 0.8 * np.exp(-b * 0.001))[None, :]
    with pytest.raises(ValueError, match="at least 2"):
        DeploymentValidityMonitor().fit(one_row, b=b)
