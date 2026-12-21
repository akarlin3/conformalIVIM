"""Regression tests for escalated S0/P0 audit fixes in conformalIVIM."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from conformal_ivim.conformal import ConformalIVIM
from conformal_ivim.estimators import IVIMQuantileRegressor
from conformal_ivim.forward import DEFAULT_B_VALUES, generate_cohort, simulate_ivim_signal
from conformal_ivim.ood import VoxelOODDetector


@pytest.mark.parametrize(
    ("n_cal", "n_nan"),
    [
        (200, 1),
        (20, 1),
        (200, 11),
    ],
)
def test_voxel_ood_detector_drops_nonfinite_calibration_rows(n_cal: int, n_nan: int) -> None:
    b = DEFAULT_B_VALUES
    cal = simulate_ivim_signal(
        b,
        D=np.full(n_cal, 1.0e-3),
        Dstar=np.full(n_cal, 20.0e-3),
        f=np.full(n_cal, 0.20),
        snr=30.0,
        seed=12,
    )
    cal[:n_nan, 2] = np.nan

    test_spikes = simulate_ivim_signal(
        b,
        D=np.full(10, 1.0e-3),
        Dstar=np.full(10, 20.0e-3),
        f=np.full(10, 0.20),
        snr=30.0,
        seed=99,
    )
    test_spikes[:, 3] *= 5.0

    det = VoxelOODDetector(alpha_ood=0.05, seed=0).fit(cal, b=b)
    assert det.n_cal_ == n_cal - n_nan
    assert det.res_scale_ < 100.0
    assert det.maha_scale_ < 100.0
    assert det.knn_scale_ < 100.0

    res = det.predict_ood(test_spikes)
    assert int(np.sum(res["ood_mask"])) == 10

    # Non-finite test voxels must still be flagged OOD
    bad_test = test_spikes[:2].copy()
    bad_test[0, 1] = np.nan
    bad_res = det.predict_ood(bad_test)
    assert bool(bad_res["ood_mask"][0]) is True


def test_voxel_ood_detector_19_with_1_nan_keeps_scores_uncorrupted() -> None:
    b = DEFAULT_B_VALUES
    cal = simulate_ivim_signal(
        b,
        D=np.full(19, 1.0e-3),
        Dstar=np.full(19, 20.0e-3),
        f=np.full(19, 0.20),
        snr=30.0,
        seed=12,
    )
    cal[0, 2] = np.nan

    test_spikes = simulate_ivim_signal(
        b,
        D=np.full(10, 1.0e-3),
        Dstar=np.full(10, 20.0e-3),
        f=np.full(10, 0.20),
        snr=30.0,
        seed=99,
    )
    test_spikes[:, 3] *= 5.0

    det = VoxelOODDetector(alpha_ood=0.05, seed=0).fit(cal, b=b)
    assert det.n_cal_ == 18
    assert det.res_scale_ < 100.0
    res = det.predict_ood(test_spikes)
    # Every spike strictly exceeds all 18 finite calibration scores; exact finite-sample p-value is 1/19
    assert np.all(res["scores"] > float(np.max(det.cal_scores_)))
    np.testing.assert_allclose(res["p_values"], 1.0 / 19.0)


def test_voxel_ood_detector_requires_two_finite_cal_rows_and_handles_resid_path() -> None:
    rng = np.random.default_rng(7)
    feat = rng.normal(size=(25, 9))
    resid = np.abs(rng.normal(scale=0.02, size=25))
    feat[0, 0] = np.nan
    resid[1] = np.inf

    det = VoxelOODDetector(alpha_ood=0.05).fit(feat, resid)
    assert det.n_cal_ == 23
    assert det.res_scale_ < 100.0

    # Only 1 finite calibration row left -> ValueError
    only_one = feat[:3].copy()
    only_one[0, 0] = np.nan
    only_one[1, 0] = np.inf
    with pytest.raises(ValueError, match="at least 2 finite"):
        VoxelOODDetector().fit(only_one, resid[:3])


class _OracleNormalQuantileEstimator:
    def predict_interval(self, X, alpha: float = 0.10):
        n = np.asarray(X).shape[0]
        z = float(norm.ppf(1.0 - alpha / 2.0))
        return np.full((n, 1), -z), np.full((n, 1), z)


def test_cqr_predict_interval_alpha_override_is_noninverted_and_calibrated() -> None:
    rng = np.random.default_rng(2026)
    n_cal, n_test = 2000, 2000
    X_cal = rng.normal(size=(n_cal, 2))
    Y_cal = rng.normal(size=(n_cal, 1))
    X_test = rng.normal(size=(n_test, 2))
    Y_test = rng.normal(size=(n_test, 1))

    strata_cal = np.where(np.arange(n_cal) % 2 == 0, "a", "b")
    strata_test = np.where(np.arange(n_test) % 2 == 0, "a", "b")

    cp = ConformalIVIM(
        estimator=_OracleNormalQuantileEstimator(),
        method="cqr",
        alpha=0.10,
    ).calibrate(X_cal, Y_cal, strata=strata_cal)

    # Standard path
    lo, hi = cp.predict_interval(X_test, alpha=0.50)
    assert np.all(lo <= hi)
    cov = float(np.mean((Y_test >= lo) & (Y_test <= hi)))
    assert 0.45 <= cov <= 0.55

    # Mondrian path
    lo_m, hi_m = cp.predict_interval(X_test, alpha=0.50, strata=strata_test)
    assert np.all(lo_m <= hi_m)
    cov_m = float(np.mean((Y_test >= lo_m) & (Y_test <= hi_m)))
    assert 0.45 <= cov_m <= 0.55

    # Weighted path
    w_cal = np.ones(n_cal, dtype=float)
    w_test = np.ones(n_test, dtype=float)
    lo_w, hi_w = cp.predict_interval(X_test, alpha=0.50, weights_cal=w_cal, weights_test=w_test)
    assert np.all(lo_w <= hi_w)
    cov_w = float(np.mean((Y_test >= lo_w) & (Y_test <= hi_w)))
    assert 0.45 <= cov_w <= 0.55

    # Invalid alpha rejected
    for bad_alpha in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            cp.predict_interval(X_test, alpha=bad_alpha)


def test_cqr_ivim_quantile_regressor_alpha_override_no_keyerror() -> None:
    cohort = generate_cohort(n_train=120, n_cal=60, n_test=40, snr_grid=(30,), seed=42)
    qr = IVIMQuantileRegressor(quantile_levels=(0.05, 0.95), random_state=42, max_iter=30)
    cp = ConformalIVIM(estimator=qr, method="cqr", alpha=0.10).fit_calibrate(
        cohort.signals["train"],
        cohort.params["train"],
        cohort.signals["cal"],
        cohort.params["cal"],
    )
    lo, hi = cp.predict_interval(cohort.signals["test"], alpha=0.20)
    assert lo.shape == (40, 3)
    assert np.all(lo <= hi)
