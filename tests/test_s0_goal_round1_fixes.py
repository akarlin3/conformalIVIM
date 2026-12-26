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


def test_ci_09_loo_maha_exact_and_monitor_reexport() -> None:
    from conformal_ivim.monitor import VoxelOODDetector as MonitorVoxelOODDetector

    assert MonitorVoxelOODDetector is VoxelOODDetector

    rng = np.random.default_rng(7)
    n, p = 20, 2
    X = rng.normal(size=(n, p))
    resid = np.abs(rng.normal(size=n))
    mon = DeploymentValidityMonitor(fpr=0.05, n_null=32, seed=0).fit(X, cal_resid=resid)

    Z = (X - mon.mu_) / mon.sd_
    brute = np.empty(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Zm = Z[mask]
        mu_m = Zm.mean(axis=0)
        cov_m = np.atleast_2d(np.cov(Zm, rowvar=False)) + np.eye(p) * 1e-6
        diff = Z[i] - mu_m
        brute[i] = np.sqrt(float(diff @ np.linalg.inv(cov_m) @ diff))
    np.testing.assert_allclose(mon.cal_maha_, brute, rtol=1e-4, atol=1e-4)

    # Verify VoxelOODDetector uses the same unbiased LOO prefactor on features
    feat9 = rng.normal(size=(25, 9))
    resid9 = np.abs(rng.normal(size=25))
    det = VoxelOODDetector(alpha_ood=0.05, seed=0)
    raw = det._raw_components_from_signals(feat9, resid9, b=det.b, is_calibration=True)
    Zd = (feat9 - det.feat_mu_) / det.feat_sd_
    brute_d = np.empty(25, dtype=float)
    for i in range(25):
        mask = np.ones(25, dtype=bool)
        mask[i] = False
        Zm = Zd[mask]
        mu_m = Zm.mean(axis=0)
        cov_m = np.atleast_2d(np.cov(Zm, rowvar=False)) + np.eye(9) * 1e-5
        diff = Zd[i] - mu_m
        brute_d[i] = np.sqrt(float(diff @ np.linalg.inv(cov_m) @ diff))
    np.testing.assert_allclose(raw["mahalanobis"], brute_d, rtol=1e-3, atol=1e-3)

