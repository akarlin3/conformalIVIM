# Conformal Intervals for IVIM

## 1. 1D Single-Echo Split-Conformal & CQR Calibration

<!-- AUTHOR PROSE: Explain finite-sample marginal coverage guarantees under exchangeability, why CQR sharpens intervals across heterogeneous SNR and signal curvature compared with global split-conformal radii, and why 1D single-echo decay curves exhibit conditional under-coverage in the high-D* stratum. -->

```python
import numpy as np
from conformal_ivim import (
    CLINICAL_B,
    ConformalIVIM,
    NLLSEstimator,
    coverage_by_stratum,
    empirical_coverage,
    generate_cohort,
    regime_terciles,
)

cohort = generate_cohort(
    n_train=500, n_cal=250, n_test=250,
    snr_grid=(15, 30, 50), b=CLINICAL_B, seed=42,
)
X_tr, Y_tr = cohort.signals["train"], cohort.params["train"]
X_cal, Y_cal = cohort.signals["cal"], cohort.params["cal"]
X_te, Y_te = cohort.signals["test"], cohort.params["test"]

# Split-conformal wrapping bounded 1D NLLS
split_model = ConformalIVIM(
    estimator=NLLSEstimator(b=CLINICAL_B),
    method="split",
    alpha=0.10,
).fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)
lo_sp, hi_sp = split_model.predict_interval(X_te)

# Conformalized Quantile Regression (CQR)
cqr_model = ConformalIVIM(
    method="cqr",
    alpha=0.10,
    b=CLINICAL_B,
    random_state=0,
).fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)
lo_cqr, hi_cqr = cqr_model.predict_interval(X_te)

# Marginal and high-D* tercile conditional coverage
regimes, _ = regime_terciles(Y_te[:, 1], n=3)
for name, lo, hi in (("Split-NLLS", lo_sp, hi_sp), ("CQR", lo_cqr, hi_cqr)):
    marg_dstar = empirical_coverage(lo[:, 1], hi[:, 1], Y_te[:, 1])
    by_tercile = coverage_by_stratum(lo[:, 1], hi[:, 1], Y_te[:, 1], regimes)
    print(
        f"{name:<10s} | D* marginal={marg_dstar:.3f} | "
        f"high-D* tercile={by_tercile[2]['coverage']:.3f} | "
        f"median width={np.median(hi[:, 1] - lo[:, 1]):.4f}"
    )
```

## 2. 2D Multi-Echo $(b, \mathrm{TE})$ Rescue

<!-- AUTHOR PROSE: Explain how joint 2D (b, TE) diffusion-relaxometry leverages differential transverse relaxation (T2_blood vs. T2_tissue) to condition the Fisher information matrix at high D* and rescue high-D* interval sharpness and conditional coverage. -->

```python
import numpy as np
from conformal_ivim import (
    CLINICAL_B,
    ConformalIVIM,
    NLLSEstimator,
    compute_crlb,
    coverage_by_stratum,
    empirical_coverage,
    regime_terciles,
    simulate_ivim_signal,
)

rng = np.random.default_rng(42)
b_flat = np.tile(CLINICAL_B, 2)
te_flat = np.repeat(np.array([45.0, 90.0]), len(CLINICAL_B))

# Compare 1D vs. 2D Cramér-Rao lower bound for D* at a high-D* voxel
crlb_1d = compute_crlb(CLINICAL_B, D=1.2e-3, Dstar=85.0e-3, f=0.20, snr=30.0)
crlb_2d = compute_crlb(b_flat, te=te_flat, D=1.2e-3, Dstar=85.0e-3, f=0.20, snr=30.0)
print(f"1D CRLB(D*): {crlb_1d['Dstar']:.5f} | 2D CRLB(D*): {crlb_2d['Dstar']:.5f}")

def sample_2d(n: int, snr: float = 30.0):
    D = rng.uniform(0.5e-3, 3.0e-3, size=n)
    Dstar = rng.uniform(10.0e-3, 100.0e-3, size=n)
    f = rng.uniform(0.05, 0.40, size=n)
    Y = np.column_stack([D, Dstar, f])
    X = simulate_ivim_signal(
        b_flat, D=D, Dstar=Dstar, f=f, te=te_flat, snr=snr, noise="rician", rng=rng
    )
    return X, Y

X_cal_2d, Y_cal_2d = sample_2d(240)
X_te_2d, Y_te_2d = sample_2d(240)

model_2d = ConformalIVIM(
    estimator=NLLSEstimator(b=b_flat, te=te_flat),
    method="split",
    alpha=0.10,
).calibrate(X_cal_2d, Y_cal_2d)
lo_2d, hi_2d = model_2d.predict_interval(X_te_2d)

regimes_2d, _ = regime_terciles(Y_te_2d[:, 1], n=3)
by_tercile_2d = coverage_by_stratum(lo_2d[:, 1], hi_2d[:, 1], Y_te_2d[:, 1], regimes_2d)
print(
    f"2D Split-VarPro | D* marginal={empirical_coverage(lo_2d[:, 1], hi_2d[:, 1], Y_te_2d[:, 1]):.3f} | "
    f"high-D* tercile={by_tercile_2d[2]['coverage']:.3f} | "
    f"median width={np.median(hi_2d[:, 1] - lo_2d[:, 1]):.4f}"
)
```
