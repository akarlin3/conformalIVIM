# `conformalIVIM` (`conformal-ivim`)

[![CI](https://github.com/akarlin3/conformalIVIM/actions/workflows/ci.yml/badge.svg)](https://github.com/akarlin3/conformalIVIM/actions/workflows/ci.yml)
[![Docs](https://github.com/akarlin3/conformalIVIM/actions/workflows/docs.yml/badge.svg)](https://akarlin3.github.io/conformalIVIM/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20694662.svg)](https://doi.org/10.5281/zenodo.20694662)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/akarlin3/conformalIVIM/blob/main/LICENSE)
[![Interactive Sandbox](https://img.shields.io/badge/Live%20Demo-demo.averynik.org-amber.svg)](https://demo.averynik.org)

**Distribution-free conformal prediction intervals and label-free deployment monitoring for IVIM diffusion MRI.**

!!! tip "Interactive Sandbox (`$0.00` Client-Side Web App)"
    Explore Split-Conformal, CQR, high-$D^*$ conditional coverage, 2D $(b, \mathrm{TE})$ rescue, and label-free deployment shift monitoring interactively at [**demo.averynik.org**](https://demo.averynik.org).

## Installation

```bash
pip install conformal-ivim
```

For documentation tooling or development/testing dependencies:

```bash
pip install "conformal-ivim[docs]"
```

## 5-Line Quickstart

```python
from conformal_ivim import ConformalIVIM, generate_cohort

cohort = generate_cohort(n_train=400, n_cal=400, n_test=200, seed=42)
model = ConformalIVIM(method="cqr", alpha=0.10, random_state=0)
model.fit_calibrate(cohort.signals["train"], cohort.params["train"], cohort.signals["cal"], cohort.params["cal"])
lower, upper = model.predict_interval(cohort.signals["test"])
```

## Documentation Guide

- [Conformal Intervals for IVIM](tutorials/conformal_intervals.md) — 1D split-conformal vs. CQR intervals, high-$D^*$ conditional coverage, and 2D $(b, \mathrm{TE})$ rescue.
- [Deployment Shift Monitoring](tutorials/deployment_monitor.md) — label-free two-sample cohort shift alerts, importance reweighting, and per-voxel conformal OOD gating.
- [API Reference](api.md) — complete module and symbol documentation generated from `src/conformal_ivim/`.

## AveryCorp Suite I Ecosystem

`conformalIVIM` is **Stage 2** of the **Suite I Clinical Quantitative-MRI Trust Spine** (`Diagnose -> Calibrate -> Benchmark`):

- **Stage 1 — [`sextant-ivim` (`sextantIVIM`)](https://github.com/akarlin3/sextantIVIM):** Forward 1D/2D NLLS fitting, Fisher Cramér–Rao lower bounds, and assumption-free $D^*$ boundary-railing diagnostics.
- **Stage 2 — [`conformal-ivim` (`conformalIVIM`)](https://github.com/akarlin3/conformalIVIM):** Finite-sample Split/CQR/Mondrian/ACI conformal calibration, label-free deployment monitoring, and per-voxel OOD gating.
- **Stage 3 — [`IVIMBench`](https://github.com/akarlin3/IVIMBench):** Canonical digital reference object (DRO) phantoms, calibration rulers, and closed-loop adaptive radiotherapy benchmarks.

## Citation

If you use `conformal-ivim` in your research, please cite the companion *Magnetic Resonance in Medicine* manuscript and Zenodo software archive ([`CITATION.cff`](https://github.com/akarlin3/conformalIVIM/blob/main/CITATION.cff)):

- **Manuscript:** Karlin A. *Distribution-Free Conformal Uncertainty Calibration for IVIM Parameter Maps: Characterizing High-$D^{*}$ Conditional Coverage Limits in Single- and Multi-Echo Acquisitions.* *Magnetic Resonance in Medicine* (2026).
- **Zenodo Archive:** [https://doi.org/10.5281/zenodo.20694662](https://doi.org/10.5281/zenodo.20694662) (`10.5281/zenodo.20694662`).
