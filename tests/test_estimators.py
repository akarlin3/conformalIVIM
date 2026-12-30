"""Tests for 1D/2D NLLS and gradient-boosted quantile IVIM base estimators."""
import numpy as np
import pytest

from conformal_ivim.estimators import (
    IVIMQuantileRegressor,
    NLLSEstimator,
    fit_nlls,
    fit_nlls_batch,
    fit_varpro_2d_batch,
    nlls_fit_and_noise,
)
from conformal_ivim.forward import (
    CLINICAL_B,
    DEFAULT_B_VALUES,
    generate_cohort,
    ivim_signal,
    ivim_signal_2d,
)

CLEAN_CASES = [
    (0.8e-3, 15e-3, 0.10),
    (1.5e-3, 50e-3, 0.20),
    (1.2e-3, 30e-3, 0.30),
    (2.5e-3, 90e-3, 0.35),
    (1.0e-3, 10e-3, 0.05),
]


@pytest.mark.parametrize("D,Dstar,f", CLEAN_CASES)
def test_clean_recovery_returns_truth(D, Dstar, f):
    s = ivim_signal(DEFAULT_B_VALUES, D, Dstar, f, S0=1.0)
    est = fit_nlls(s, DEFAULT_B_VALUES)
    assert est["D"] == pytest.approx(D, rel=1e-2)
    assert est["Dstar"] == pytest.approx(Dstar, rel=1e-2)
    assert est["f"] == pytest.approx(f, rel=1e-2)


def test_clean_recovery_grid_max_error_small():
    rng = np.random.default_rng(0)
    max_rel = 0.0
    for _ in range(60):
        D = rng.uniform(0.5e-3, 3.0e-3)
        Dstar = rng.uniform(10e-3, 100e-3)
        f = rng.uniform(0.05, 0.40)
        s = ivim_signal(DEFAULT_B_VALUES, D, Dstar, f, S0=1.0)
        est = fit_nlls(s, DEFAULT_B_VALUES)
        for truth, key in [(D, "D"), (Dstar, "Dstar"), (f, "f")]:
            max_rel = max(max_rel, abs(est[key] - truth) / truth)
    assert max_rel < 1e-2


def test_batch_fit_shape_and_order():
    truths = np.array([[1.0e-3, 20e-3, 0.1], [1.8e-3, 60e-3, 0.25]])
    signals = np.stack([ivim_signal(DEFAULT_B_VALUES, *t) for t in truths])
    out = fit_nlls_batch(signals, DEFAULT_B_VALUES)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out, truths, rtol=1e-2)

    est_cls = NLLSEstimator(b=DEFAULT_B_VALUES).fit()
    np.testing.assert_allclose(est_cls.predict(signals), out)


def test_fit_varpro_2d_batch_recovers_high_dstar_parameters():
    b_flat = np.tile(CLINICAL_B, 2)
    te_flat = np.repeat(np.array([45.0, 90.0]), len(CLINICAL_B))
    D_true = np.array([1.0e-3, 1.4e-3])
    Ds_true = np.array([25.0e-3, 85.0e-3])
    f_true = np.array([0.18, 0.24])
    sig = ivim_signal_2d(
        b_flat[None, :],
        te_flat[None, :],
        D_true[:, None],
        Ds_true[:, None],
        f_true[:, None],
        S0=1.0,
        T2_tissue=50.0,
        T2_blood=150.0,
    )
    theta_hat, s0_hat, _, _ = fit_varpro_2d_batch(sig, b_flat, te_flat)
    assert np.allclose(theta_hat[:, 0], D_true, atol=1e-4)
    assert np.allclose(theta_hat[:, 1], Ds_true, rtol=0.05)
    assert np.allclose(theta_hat[:, 2], f_true, atol=0.02)
    assert np.allclose(s0_hat, 1.0, atol=0.03)


def test_quantile_regressor_fit_and_predict_interval():
    cohort = generate_cohort(250, 50, 40, snr_grid=(20, 50), seed=11)
    qreg = IVIMQuantileRegressor(
        quantile_levels=(0.05, 0.95), max_iter=60, random_state=0
    )
    qreg.fit(cohort.signals["train"], cohort.params["train"])
    lo, hi = qreg.predict_interval(cohort.signals["test"], alpha=0.10)
    assert lo.shape == (40, 3)
    assert hi.shape == (40, 3)
    assert np.mean(hi >= lo) > 0.95


def test_quantile_regressor_sorts_crossing_quantiles():
    class _ConstPred:
        def __init__(self, val: float) -> None:
            self.val = val

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.full(X.shape[0], self.val, dtype=float)

    qreg = IVIMQuantileRegressor(quantile_levels=(0.05, 0.95))
    qreg.n_outputs_ = 1
    qreg.models_ = {(0, 0.05): _ConstPred(2.5), (0, 0.95): _ConstPred(1.5)}
    lo, hi = qreg.predict_interval(np.zeros((3, 2)), alpha=0.10)
    np.testing.assert_allclose(lo, 1.5)
    np.testing.assert_allclose(hi, 2.5)
    assert np.all(hi >= lo)


def test_fit_nlls_enforces_dstar_ge_d_on_overlapping_bounds():
    rng = np.random.default_rng(7)
    clean = ivim_signal(DEFAULT_B_VALUES, D=3.5e-3, Dstar=3.8e-3, f=0.25, S0=1.0)
    for _ in range(50):
        noisy = clean + rng.normal(0.0, 0.02, size=clean.shape)
        est = fit_nlls(noisy, DEFAULT_B_VALUES)
        assert est["Dstar"] >= est["D"] - 1e-12
        assert 0.1e-3 <= est["D"] <= 4.0e-3
        assert 3.0e-3 <= est["Dstar"] <= 300.0e-3


def test_fit_nlls_validates_signal_b_shapes_and_tail_rank():
    with pytest.raises(ValueError, match="equal length"):
        fit_nlls(np.ones(5), DEFAULT_B_VALUES)
    with pytest.raises(ValueError, match="1D"):
        fit_nlls(np.ones((2, DEFAULT_B_VALUES.size)), DEFAULT_B_VALUES)
    with pytest.raises(ValueError, match="1D"):
        fit_nlls(np.ones(DEFAULT_B_VALUES.size), DEFAULT_B_VALUES[None, :])
    with pytest.raises(ValueError, match="finite"):
        b_bad = DEFAULT_B_VALUES.copy()
        b_bad[-1] = np.nan
        fit_nlls(np.ones_like(b_bad), b_bad)

    # Duplicate high-b values should not raise RankWarning or fail initialization
    b_dup = np.array([0.0, 20.0, 50.0, 200.0, 200.0])
    sig_dup = ivim_signal(b_dup, D=1.0e-3, Dstar=20.0e-3, f=0.15, S0=1.0)
    est = fit_nlls(sig_dup, b_dup)
    assert np.isfinite(est["D"]) and np.isfinite(est["Dstar"]) and np.isfinite(est["f"])
    assert est["Dstar"] >= est["D"] - 1e-12


def test_fit_varpro_2d_batch_scales_s0_isolates_bad_rows_and_nlls_dof():
    b_flat = np.tile(CLINICAL_B, 2)
    te_flat = np.repeat(np.array([45.0, 90.0]), len(CLINICAL_B))
    sig_ok = ivim_signal_2d(
        b_flat,
        te_flat,
        D=1.0e-3,
        Dstar=25.0e-3,
        f=0.20,
        S0=500.0,
        T2_tissue=50.0,
        T2_blood=150.0,
    )
    sig_nan = sig_ok.copy()
    sig_nan[0] = np.nan
    sig_zero = np.zeros_like(sig_ok)
    batch = np.stack([sig_ok, sig_nan, sig_zero], axis=0)

    theta_hat, s0_hat, sigma_hat, snr_hat = fit_varpro_2d_batch(batch, b_flat, te_flat)
    assert np.allclose(theta_hat[0], [1.0e-3, 25.0e-3, 0.20], rtol=0.05, atol=1e-4)
    assert s0_hat[0] == pytest.approx(500.0, rel=0.03)
    assert sigma_hat[0] < 1.0
    assert np.isfinite(snr_hat[0])
    assert np.all(np.isnan(theta_hat[1:]))
    assert np.all(np.isnan(s0_hat[1:]))
    assert np.all(np.isnan(sigma_hat[1:]))
    assert np.all(np.isnan(snr_hat[1:]))

    # nlls_fit_and_noise uses residual DOF = max(M - 4, 1) rather than ddof=0 mean-centered std
    b_short = np.array([0.0, 20.0, 50.0, 150.0, 400.0, 800.0])
    clean = ivim_signal(b_short, D=1.2e-3, Dstar=30.0e-3, f=0.20, S0=1.0)
    resid = np.array([0.02, -0.02, 0.015, -0.015, 0.01, -0.01])
    noisy = clean + resid
    theta_n, s0_n, sigma_n = nlls_fit_and_noise(noisy[None, :], b_short)
    model_n = ivim_signal(b_short, *theta_n[0], S0=s0_n[0])
    expected_sigma = max(float(np.sqrt(np.sum((noisy - model_n) ** 2) / (b_short.size - 4))), 1e-3)
    assert sigma_n[0] == pytest.approx(expected_sigma, rel=1e-12)

