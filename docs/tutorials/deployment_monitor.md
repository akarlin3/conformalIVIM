# Deployment Shift Monitoring & Voxel OOD Gating

## 1. Label-Free Two-Sample Cohort Shift Monitoring

Conformal coverage guarantees hold when calibration and deployment batches are exchangeable. In clinical diffusion MRI, scanner drift, SNR drops, or multi-compartment signal departures can break exchangeability when no reference parameter labels are available. `DeploymentValidityMonitor` combines a 9-feature observable Mahalanobis / Hotelling $T^2$ batch test with standardized bi-exponential NLLS residual norms at controlled false-positive rate $\alpha_{\text{monitor}}$.

```python
import numpy as np
from conformal_ivim import (
    DEFAULT_B_VALUES,
    DeploymentValidityMonitor,
    simulate_ivim_signal,
)

rng = np.random.default_rng(7)
b = DEFAULT_B_VALUES

def sample_signals(n: int, snr: float = 30.0, family: str = "biexp"):
    D = rng.uniform(0.5e-3, 3.0e-3, size=n)
    Dstar = rng.uniform(10.0e-3, 100.0e-3, size=n)
    f = rng.uniform(0.05, 0.40, size=n)
    X = simulate_ivim_signal(
        b, D=D, Dstar=Dstar, f=f, snr=snr, noise="rician", family=family, rng=rng
    )
    return X, np.column_stack([D, Dstar, f])

X_cal, Y_cal = sample_signals(200, snr=30.0)
X_nom, _ = sample_signals(150, snr=30.0)
X_snr_shift, _ = sample_signals(150, snr=10.0)
X_triexp, _ = sample_signals(150, snr=30.0, family="triexp")

monitor = DeploymentValidityMonitor(fpr=0.05, seed=0).fit_signals(X_cal, b=b)

for label, X_batch in (
    ("Nominal (ID)", X_nom),
    ("SNR Shift (10)", X_snr_shift),
    ("Tri-exp Misspec", X_triexp),
):
    rep = monitor.evaluate_signals(X_batch)
    print(
        f"{label:<16s} | fires={str(rep['fires']):<5s} | "
        f"Hotelling T2={rep['maha']['hotelling_t2']:7.2f} "
        f"(p={rep['maha']['hotelling_p']:.2e}) | "
        f"std_resid_z={rep['resid']['std_z_score']:+.2f}"
    )
```

## 2. Covariate-Shift Importance Reweighting & Per-Voxel OOD Gating

Under covariate shift across observable features $P(X)$, likelihood-ratio importance weights (`estimate_importance_weights`) reweight calibration residuals at inference time, whereas `VoxelOODDetector` computes per-voxel conformal $p$-values and raises a scan-level repeat flag when corrupted or out-of-distribution voxels exceed expected false-discovery bounds.

```python
import numpy as np
from conformal_ivim import (
    DEFAULT_B_VALUES,
    ConformalIVIM,
    VoxelOODDetector,
    estimate_importance_weights,
    extract_observable_features,
    generate_cohort,
    simulate_ivim_signal,
)

b = DEFAULT_B_VALUES
cohort = generate_cohort(
    n_train=300, n_cal=200, n_test=150, snr_grid=(30,), b=b, seed=42
)
X_tr, Y_tr = cohort.signals["train"], cohort.params["train"]
X_cal, Y_cal = cohort.signals["cal"], cohort.params["cal"]
X_nom = cohort.signals["test"]

model = ConformalIVIM(method="cqr", alpha=0.10, b=b, random_state=0)
model.fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)

# Likelihood-ratio importance weighting under covariate shift
rng = np.random.default_rng(123)
X_cov_shift = simulate_ivim_signal(
    b,
    D=rng.uniform(0.6e-3, 1.4e-3, size=120),
    Dstar=rng.uniform(40.0e-3, 95.0e-3, size=120),
    f=rng.uniform(0.15, 0.38, size=120),
    snr=20.0,
    rng=rng,
)
_, feat_cal, _ = extract_observable_features(X_cal, b=b)
_, feat_shift, _ = extract_observable_features(X_cov_shift, b=b)
w_cal, w_test, _ = estimate_importance_weights(feat_cal, feat_shift, seed=0)
lo_w, hi_w = model.predict_interval(X_cov_shift, weights_cal=w_cal, weights_test=w_test)
print("Weighted CQR shapes:", lo_w.shape, hi_w.shape)

# Per-voxel conformal OOD gate & conservative interval adjustment
X_corrupted = np.vstack([
    X_nom[:100],
    simulate_ivim_signal(
        b,
        D=np.full(50, 2.5e-3),
        Dstar=np.full(50, 140.0e-3),
        f=np.full(50, 0.45),
        snr=5.0,
        seed=99,
    ),
])
ood = VoxelOODDetector(alpha_ood=0.05, b=b).fit(X_cal)
det = ood.detect(X_corrupted, conformal_model=model)
print(
    f"Flagged OOD fraction: {det['ood_fraction']:.3f} | "
    f"Repeat scan alert: {det['repeat_scan']}"
)
```
