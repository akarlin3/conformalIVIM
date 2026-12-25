# `conformalIVIM` (`conformal-ivim`)

[![PyPI version](https://img.shields.io/pypi/v/conformal-ivim.svg)](https://pypi.org/project/conformal-ivim/)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/akarlin3/conformalIVIM/actions/workflows/ci.yml/badge.svg)](https://github.com/akarlin3/conformalIVIM/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-IVIMBench%20Hub-indigo.svg)](https://akarlin3.github.io/IVIMBench/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20694662.svg)](https://doi.org/10.5281/zenodo.20694662)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Typed: PEP 561](https://img.shields.io/badge/typing-PEP%20561-informational.svg)](src/conformal_ivim/py.typed)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-demo.averynik.org-amber.svg)](https://demo.averynik.org/?mod=ivim)

**Distribution-free conformal prediction intervals and label-free deployment monitoring for IVIM diffusion MRI.**

> **Unified Docs & Interactive Demo:** [Unified IVIM Documentation (`akarlin3.github.io/IVIMBench`)](https://akarlin3.github.io/IVIMBench/) · [Interactive Explorer (`demo.averynik.org/?mod=ivim`)](https://demo.averynik.org/?mod=ivim)  
> **Scenario Presets:** [Healthy Liver](https://demo.averynik.org/?mod=ivim&scenario=healthy_liver) · [High-$D^*$ Wall](https://demo.averynik.org/?mod=ivim&scenario=high_dstar_wall) · [2D Multi-Echo Rescue](https://demo.averynik.org/?mod=ivim&scenario=multi_echo_rescue)

`conformal-ivim` provides finite-sample, distribution-free per-voxel uncertainty intervals for intravoxel incoherent motion (IVIM) diffusion-weighted MRI parameters $(D, D^{*}, f)$ alongside a label-free two-sample deployment validity monitor and per-voxel conformal OOD gate that flag observable exchangeability breaks on unlabeled clinical or phantom test batches.

---

## Ecosystem Architecture (`Diagnose -> Calibrate -> Benchmark`)

- **Stage 1 — [`sextantIVIM` (`sextant-ivim`)](https://github.com/akarlin3/sextantIVIM):** Bounded NLLS fitting, analytical CRLBs, and $D^*$ boundary-railing diagnostics.
- **Stage 2 — [`conformalIVIM` (`conformal-ivim`)](https://github.com/akarlin3/conformalIVIM) (*This Package*):** Split/CQR/Mondrian/ACI finite-sample conformal calibration, cohort shift monitoring, and voxel OOD gating.
- **Stage 3 — [`IVIMBench` (`ivimbench`)](https://github.com/akarlin3/IVIMBench):** OSIPI/DRO phantoms, standardized benchmarking, acquisition design, and closed-loop RT simulation.

---

## 60-Second Installation & Quickstart

```bash
pip install conformal-ivim
```

For an editable install from source with optional plotting, volumetric NIfTI I/O, and development extras:

```bash
git clone https://github.com/akarlin3/conformalIVIM.git
cd conformalIVIM
pip install -e ".[plotting,io,dev]"
conformal-ivim demo
```

```python
from conformal_ivim import ConformalIVIM, DeploymentValidityMonitor, generate_cohort

cohort = generate_cohort(n_train=300, n_cal=250, n_test=200, seed=42)
model = ConformalIVIM(method="cqr", alpha=0.10, b=cohort.b, random_state=42)
model.fit_calibrate(
    cohort.signals["train"], cohort.params["train"], cohort.signals["cal"], cohort.params["cal"]
)
lo, hi = model.predict_interval(cohort.signals["test"])

mon = DeploymentValidityMonitor(fpr=0.05, seed=42).fit_signals(cohort.signals["cal"], b=cohort.b)
shift = mon.evaluate_signals(cohort.signals["test"])
print(f"90% intervals: {lo.shape} .. {hi.shape} | Deployment shift fires={shift['fires']}")
```

---

## Mathematical Formulation

### 1. Bi-Exponential and 2D Multi-Echo IVIM Forward Models

In 1D multi-$b$ diffusion MRI, the normalized signal decay across sensitizing $b$-values ($b \ge 0\text{ s/mm}^2$) separates slow parenchymal tissue diffusion ($D$) from fast microvascular pseudo-diffusion ($D^{*} \gg D$):

$$
\frac{S(b)}{S_0} = f \exp(-b D^{*}) + (1 - f) \exp(-b D)
$$

For 2D diffusion-relaxometry acquisitions $S(b, \mathrm{TE})$ with compartment-specific transverse relaxation constants $(T_{2,\text{blood}}, T_{2,\text{tissue}})$:

$$
S(b, \mathrm{TE}) = S_0 \left[ f \exp\!\left(-\frac{\mathrm{TE}}{T_{2,\text{blood}}}\right) \exp(-b D^{*}) + (1 - f) \exp\!\left(-\frac{\mathrm{TE}}{T_{2,\text{tissue}}}\right) \exp(-b D) \right]
$$

Magnitude MRI measurements follow a Rician noise law $y(b) = \sqrt{(S(b) + \varepsilon_{\text{re}})^2 + \varepsilon_{\text{im}}^2}$ with $\varepsilon_{\text{re}}, \varepsilon_{\text{im}} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$ and $\sigma = S_0 / \mathrm{SNR}$. Local unbiased parameter identifiability is quantified via the analytical Jacobian $J(\theta)$ and Fisher information matrix $\mathcal{I}(\theta) = \sigma^{-2} J(\theta)^\top J(\theta)$, yielding per-parameter Cramér–Rao lower bounds $\mathrm{CRLB}(\theta_k) = \sqrt{[\mathcal{I}(\theta)^{-1}]_{kk}}$ (`compute_crlb`).

### 2. Split-Conformal Prediction Intervals

Given any point estimator $\hat{\theta}(X)$ (such as segmented-initialized bounded NLLS or a neural/ensemble regressor) and a held-out calibration split $\{(X_i, \theta_i)\}_{i=1}^{n_{\text{cal}}}$, symmetric split-conformal prediction computes per-parameter absolute residual nonconformity scores:

$$
s_{i,k} = \left| \theta_{i,k} - \hat{\theta}_k(X_i) \right|, \qquad k \in \{D, D^{*}, f\}
$$

Let $\hat{q}_{1-\alpha, k}$ denote the $m$-th smallest calibration score where $m = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$. The calibrated test prediction interval is:

$$
C_{\text{split}, k}(X_{\text{test}}) = \left[ \hat{\theta}_k(X_{\text{test}}) - \hat{q}_{1-\alpha, k}, \; \hat{\theta}_k(X_{\text{test}}) + \hat{q}_{1-\alpha, k} \right]
$$

### 3. Conformalized Quantile Regression (CQR)

Because IVIM parameter uncertainty varies strongly with voxelwise SNR and signal curvature, a global split-conformal radius under-covers noisy voxels and over-covers high-SNR voxels. **Conformalized Quantile Regression** (Romano, Patterson & Candès, 2019) fits conditional lower and upper quantile regressors $\hat{q}_{\alpha/2, k}(X)$ and $\hat{q}_{1-\alpha/2, k}(X)$ on the training split and evaluates signed conformity scores on the calibration split:

$$
E_{i,k} = \max\!\left\{ \hat{q}_{\alpha/2, k}(X_i) - \theta_{i,k}, \; \theta_{i,k} - \hat{q}_{1-\alpha/2, k}(X_i) \right\}
$$

Taking the finite-sample conformal quantile $\hat{Q}_{1-\alpha, k}$ at rank $\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$ produces input-adaptive intervals:

$$
C_{\text{CQR}, k}(X_{\text{test}}) = \left[ \hat{q}_{\alpha/2, k}(X_{\text{test}}) - \hat{Q}_{1-\alpha, k}, \; \hat{q}_{1-\alpha/2, k}(X_{\text{test}}) + \hat{Q}_{1-\alpha, k} \right]
$$

Under exchangeability between calibration and test draws, **both** split-conformal and CQR satisfy the distribution-free finite-sample marginal guarantee for any base predictor:

$$
1 - \alpha \le \mathbb{P}\!\left( \theta_{\text{test}, k} \in C_k(X_{\text{test}}) \right) \le 1 - \alpha + \frac{1}{n_{\text{cal}} + 1}
$$

---

## Minimal Runnable Example on Synthetic Arrays

```python
import numpy as np
from conformal_ivim import (
    DEFAULT_B_VALUES,
    ConformalIVIM,
    DeploymentValidityMonitor,
    compute_crlb,
    empirical_coverage,
    simulate_ivim_signal,
)

rng = np.random.default_rng(42)
b = DEFAULT_B_VALUES  # 22 b-values from 0 to 800 s/mm^2

def sample_synthetic_batch(n: int, snr: float = 30.0):
    D = rng.uniform(0.5e-3, 3.0e-3, size=n)
    Dstar = rng.uniform(10.0e-3, 100.0e-3, size=n)
    f = rng.uniform(0.05, 0.40, size=n)
    Y = np.column_stack([D, Dstar, f])
    X = simulate_ivim_signal(b, D=D, Dstar=Dstar, f=f, snr=snr, noise="rician", rng=rng)
    return X, Y

X_train, Y_train = sample_synthetic_batch(800, snr=30.0)
X_cal, Y_cal = sample_synthetic_batch(600, snr=30.0)
X_test, Y_test = sample_synthetic_batch(500, snr=30.0)

# 1. Fit & calibrate Conformalized Quantile Regression (90% nominal coverage)
cqr_ivim = ConformalIVIM(method="cqr", alpha=0.10, random_state=0)
cqr_ivim.fit_calibrate(X_train, Y_train, X_cal, Y_cal)
lower, upper = cqr_ivim.predict_interval(X_test)

for idx, name in enumerate(("D", "Dstar", "f")):
    cov = empirical_coverage(lower[:, idx], upper[:, idx], Y_test[:, idx])
    med_w = float(np.median(upper[:, idx] - lower[:, idx]))
    print(f"{name:>5s} | realized coverage = {cov:.3f} (nominal 0.900) | median width = {med_w:.5f}")

# 2. Compute analytical Cramér-Rao lower bounds at a representative high-D* voxel
bounds = compute_crlb(b, D=1.2e-3, Dstar=85.0e-3, f=0.20, snr=30.0)
print("CRLB stds:", {k: round(v, 6) for k, v in bounds.items()})

# 3. Monitor unlabeled deployment batches for exchangeability breaks
monitor = DeploymentValidityMonitor(fpr=0.05, seed=0).fit_signals(X_cal, b=b)
X_shifted, _ = sample_synthetic_batch(300, snr=8.0)  # severe SNR domain shift

print("In-distribution alert:", monitor.evaluate_signals(X_test)["fires"])
print("SNR-shifted alert:    ", monitor.evaluate_signals(X_shifted)["fires"])
```

---

## Observable Deployment Monitoring Under Domain Shift

Conformal coverage guarantees rely on **exchangeability** between the labeled synthetic (or phantom) calibration cohort and the target deployment cohort. In clinical DWI, scanner changes, coil configurations, severe SNR degradation, partial-volume spill-in, or multi-compartment tissue physics can break exchangeability without any ground-truth labels available to measure miscoverage directly.

`DeploymentValidityMonitor` implements a **label-free, two-sample aggregate validity monitor** controlled at false-positive rate $\alpha_{\text{monitor}}$ (`fpr=0.05` by default) combining two complementary observable test families:

1. **Family 1 — Summary-Space Mahalanobis & Hotelling $T^2$ (`report["maha"]`)**:
   Extracts 9 observable per-voxel features from unlabeled decay curves—4 model-free shape descriptors (low-$b$ log-slope, high-$b$ log-slope, bi-exponential curvature, and $b \approx 30\text{ s/mm}^2$ early drop) plus plug-in NLLS estimates $(\hat{D}, \hat{D}^{*}, \hat{f}, \widehat{\mathrm{SNR}}, \log\hat{\sigma})$. Evaluates per-voxel Mahalanobis distances against the standardized calibration covariance alongside a multivariate two-sample **Hotelling $T^2$** batch mean test (`hotelling_t2`, `hotelling_p`) to capture subtle distributional shifts whose single-voxel ROC-AUC is near chance ($\sim 0.52$) yet accumulate high statistical power across a cohort or ROI batch.
2. **Family 2 — Signal-Space Residual Conformal (`report["resid"]`)**:
   Evaluates bi-exponential NLLS fit-residual norms $\|S - \hat{S}\|_2$ and noise-standardized residuals $\|S - \hat{S}\|_2 / \hat{\sigma}$ against calibration subsampling/bootstrap null thresholds (`std_z_score`, `std_p_value`) to detect forward-model misspecification (e.g., tri-exponential fast flow or non-Rician noise floors).

**Observable vs. Latent Regimes:** Whenever either family fires (`report["fires"] == True`), the calibration split is no longer exchangeable with the deployment batch; users should refrain from claiming nominal $(1 - \alpha)$ coverage or reweight calibration scores via `estimate_importance_weights` + `weighted_split_conformal` under pure covariate shift. Conversely, because the monitor inspects only observable signal statistics $P(X)$, it is intentionally blind ($\text{AUC} \approx 0.50$) to purely within-distribution latent subgroup conditioning (such as the irreducible 1D high-$D^{*}$ conditional coverage deficit when $P(X)$ is unchanged).

---

## Multi-Fraction Online Conformal Calibration (`v1.2.0`)

Longitudinal diffusion MRI studies—such as fractionated adaptive radiotherapy ($t = 1, \dots, K$)—experience progressive parenchymal cellularity changes, vascular remodeling, and coil/SNR drift across sessions. `AdaptiveConformalIVIM` (`conformal_ivim.online`) adapts per-parameter uncertainty intervals sequentially across fractions without refitting the base predictor:

- **`method="aci"` (Gibbs & Candès Adaptive Conformal Inference)**: Updates the effective miscoverage target via online pinball subgradient descent:
  $$
  \alpha_{t+1} = \alpha_t + \gamma (\alpha - \mathrm{err}_t), \qquad \gamma > 0
  $$
- **`method="conformal_pid"` (Conformal PID / Quantile Tracker)**: Combines proportional quantile tracking, nonlinear tangent-saturating integral coverage-deficit control, and smoothed score-trend forecasting to stabilize rolling coverage and interval width.
- **Label-Free Shift Coupling (`update_from_shift_score`)**: Couples directly to `DeploymentValidityMonitor` so intervals widen conservatively when observable Mahalanobis or bi-exponential residual drift increases between fractions before reference labels arrive.

```python
from conformal_ivim import AdaptiveConformalIVIM, generate_cohort

cohort = generate_cohort(n_train=200, n_cal=150, n_test=120, seed=42)
X_tr, Y_tr = cohort.signals["train"], cohort.params["train"]
X_cal, Y_cal = cohort.signals["cal"], cohort.params["cal"]
X_te, Y_te = cohort.signals["test"], cohort.params["test"]

online_cp = AdaptiveConformalIVIM(method="conformal_pid", alpha=0.10, gamma=0.08, b=cohort.b)
online_cp.fit(X_tr, Y_tr).calibrate(X_cal, Y_cal)

# Update from unlabeled fraction drift or labeled session feedback:
step = online_cp.update(X_te[:40], Y_te[:40])
lo_t, hi_t = online_cp.predict_interval(X_te[40:])
print(f"Fraction coverage={step['coverage_t']} | next intervals={lo_t.shape}")
```

---

## Single-Voxel OOD & Repeat-Scan Detection (`v1.2.0`)

Complementing the cohort-level `DeploymentValidityMonitor`, `VoxelOODDetector` (`conformal_ivim.ood`) flags localized corrupted voxels (necrotic cavities, motion/RF spikes, susceptibility dropouts) by combining:
1. Signal-space bi-exponential projection residuals,
2. Physical monotonicity and positivity violations across increasing $b$-values, and
3. Local $k$-NN (`cKDTree`) and regularized Mahalanobis distance in the 9-feature observable summary space.

Each test voxel receives an exact finite-sample conformal p-value $p_{\mathrm{OOD}, i} = (1 + \sum_{j=1}^{n_{\text{cal}}} \mathbf{1}\{T_{\text{cal}, j} \ge T_{\text{test}, i}\}) / (n_{\text{cal}} + 1)$, a boolean `ood_mask`, a scan-level `repeat_scan` alert, and conservatively widened interval guarantees (`adjusted_intervals`).

```python
from conformal_ivim import ConformalIVIM, VoxelOODDetector, generate_cohort

cohort = generate_cohort(n_train=200, n_cal=150, n_test=120, seed=42)
cqr_ivim = ConformalIVIM(method="cqr", alpha=0.10, b=cohort.b, random_state=0).fit_calibrate(
    cohort.signals["train"], cohort.params["train"], cohort.signals["cal"], cohort.params["cal"]
)
ood = VoxelOODDetector(alpha_ood=0.05, b=cohort.b).fit(cohort.signals["cal"])
det = ood.detect(cohort.signals["test"], conformal_model=cqr_ivim)
print("Flagged OOD fraction:", det["ood_fraction"], "| Repeat scan:", det["repeat_scan"])
```

---

## Clinical MLOps: PACS-to-RTSTRUCT MONAI Deploy Pipeline (`v1.4.0`)

`conformalIVIM` includes an optional, strictly isolated clinical deployment add-on (`conformal-ivim[deploy]`) that packages the conformal inference engine as a **MONAI Deploy Application Package (MAP)** connected to an **Orthanc DICOMweb** PACS server (`WADO-RS` / `STOW-RS`). Core `pip install conformal-ivim` remains strictly NumPy/SciPy-light, deterministic (`PCG64`), and PHI-free.

### End-to-End Clinical Flow

```text
Orthanc PACS (WADO-RS)
  -> MultiBDICOMLoaderOperator      (multi-b DWI + Siemens/GE/Philips tag fallbacks)
  -> ConformalIVIMInferenceOperator (CQR intervals + VoxelOODDetector + DeploymentValidityMonitor)
  -> ClinicalDICOMExportOperator    (Parametric Maps + RTSTRUCT contours + AuditAttestation JSON)
  -> Orthanc PACS (STOW-RS)
```

### Quickstart (Local Smoke Demo & Dockerized Orthanc PACS)

```bash
# 1. Install optional clinical deployment dependencies
pip install "conformal-ivim[deploy]"

# 2. Run a 100% PHI-free synthetic PACS-to-RTSTRUCT smoke demo locally
conformal-ivim deploy-demo --out ./deploy_demo_out

# 3. Launch local Orthanc DICOMweb PACS + containerized MAP (see deploy/README.md)
cd deploy && docker compose up -d orthanc
conformal-ivim pacs-roundtrip \
  --orthanc-url http://localhost:8042/dicom-web \
  --study-uid "<StudyInstanceUID>" \
  --series-uid "<SeriesInstanceUID>"
```

Outputs include standards-compliant DICOM Parametric Maps (`D_map`, `Dstar_map`, `f_map`, `D_ci_width`), a closed-planar DICOM `RTSTRUCT` (`OOD_Voxel_Alert` in `[255, 69, 0]` orange-red; `High_Uncertainty_D_CI` in `[212, 175, 55]` gold), and a timestamped `audit_log_<timestamp>.json` containing cryptographic `AuditAttestation` SHA-256 digests. See [`deploy/README.md`](deploy/README.md) for the complete clinical MLOps runbook.

---

## Package Architecture

```text
conformalIVIM/
├── .github/workflows/        # Multi-Python CI (ci.yml) & PyPI Trusted Publishing (publish.yml)
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── deploy/                   # MONAI Deploy MAP Dockerfile, Orthanc docker-compose.yml & runbook
├── src/
│   └── conformal_ivim/
│       ├── __init__.py       # Clean top-level API (ConformalIVIM, AdaptiveConformalIVIM, VoxelOODDetector, ...)
│       ├── cli.py            # `conformal-ivim demo`, `audit`, `deploy-demo`, `pacs-roundtrip` CLI
│       ├── deploy/           # Optional `[deploy]` MONAI Deploy MAP, DICOM/RTSTRUCT writers & Orthanc bridge
│       ├── forward.py        # 1D bi-exp & 2D (b, TE) IVIM physics, Rician/nc-chi noise, CRLB
│       ├── estimators.py     # Segmented-init bounded NLLS, 2D VarPro NLLS, GBR quantile regressor
│       ├── conformal.py      # Split-conformal, CQR, Mondrian, weighted/localized/conditional CP
│       ├── online.py         # Multi-fraction online ACI, Conformal PID, and shift-score adaptation
│       ├── ood.py            # Single-voxel conformal OOD p-values, repeat-scan & interval adjustment
│       ├── monitor.py        # Family-1 Mahalanobis/Hotelling T^2 & Family-2 residual shift tests
│       ├── metrics.py        # Empirical coverage, sharpness, interval score, conditional grids
│       └── py.typed          # PEP 561 inline typing marker
└── tests/                    # Property, unit, online/OOD, and CLI smoke-test suite
```

---

## Citation

If you use `conformalIVIM` (`conformal-ivim`) in your research, please cite the companion *Magnetic Resonance in Medicine* manuscript and Zenodo software archive (see [`CITATION.cff`](CITATION.cff)):

- **Manuscript:** Karlin A. *Distribution-Free Conformal Uncertainty Calibration for IVIM Parameter Maps: Characterizing High-$D^{*}$ Conditional Coverage Limits in Single- and Multi-Echo Acquisitions.* Magnetic Resonance in Medicine (2026).
- **Zenodo Archive:** [https://doi.org/10.5281/zenodo.20694662](https://doi.org/10.5281/zenodo.20694662) (`10.5281/zenodo.20694662`).

## License

Released under the [MIT License](LICENSE).
