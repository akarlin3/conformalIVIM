# Clinical MLOps Runbook: `conformalIVIM` PACS-to-RTSTRUCT MONAI Deploy MAP

This directory packages **`conformalIVIM` v1.4.0** as a containerized **MONAI Deploy Application Package (MAP)** connected to a local **Orthanc DICOMweb** PACS server.

The pipeline ingests multi-$b$ DICOM DWI series, executes:
1. **`ConformalIVIM(method="cqr", alpha=0.10)`** — calibrated per-voxel $(D, D^*, f)$ estimates and prediction interval widths (`D_ci_width`),
2. **`VoxelOODDetector`** — single-voxel conformal OOD screening (`OOD_Voxel_Alert`), and
3. **`DeploymentValidityMonitor`** — label-free two-sample cohort shift gating,

and exports standards-compliant **DICOM Parametric Maps**, a closed-planar **DICOM `RTSTRUCT`** contour set (`[255, 69, 0]` orange-red for `OOD_Voxel_Alert`, `[212, 175, 55]` gold for `High_Uncertainty_D_CI`), and a cryptographically attested ISO-8601 **`audit_log_<timestamp>.json`**.

---

## 1. Quick Local Smoke Test (No Docker Required)

Install the optional clinical deployment extra and run the 100% PHI-free synthetic end-to-end demo:

```bash
pip install "conformal-ivim[deploy]"
conformal-ivim deploy-demo --out ./deploy_demo_out
```

This generates a synthetic multi-$b$ DICOM DWI series (with a planted central tumor ROI and localized corrupted/OOD artifact patch), runs `ConformalIVIMDeployApp`, and writes:
- `deploy_demo_out/input_dwi/*.dcm` — synthetic multi-$b$ DWI series
- `deploy_demo_out/output_map/parametric_maps/*.dcm` — `D_map`, `Dstar_map`, `f_map`, `D_ci_width`
- `deploy_demo_out/output_map/rtstruct_conformal_ivim.dcm` — DICOM `RTSTRUCT` contours
- `deploy_demo_out/output_map/audit_log_<timestamp>.json` — `AuditReport` + `AuditAttestation` SHA-256 digests

---

## 2. Launch Local Orthanc PACS (`docker compose`)

From the `deploy/` directory:

```bash
docker compose up -d orthanc
```

Verify Orthanc is healthy and DICOMweb is active:
- **Orthanc Web UI:** `http://localhost:8042`
- **DICOMweb Endpoint:** `http://localhost:8042/dicom-web`
- **DICOM DIMSE Port:** `4242`

---

## 3. Push a Synthetic Multi-$b$ DWI Study to Orthanc

```python
from pathlib import Path
from conformal_ivim.deploy import (
    OrthancDICOMwebClient,
    generate_synthetic_multib_dicom_series,
    load_multib_dicom_series,
)

dwi_dir = generate_synthetic_multib_dicom_series(Path("./data/input"), seed=42)
vol = load_multib_dicom_series(dwi_dir)
print("StudyInstanceUID :", vol.study_instance_uid)
print("SeriesInstanceUID:", vol.series_instance_uid)

client = OrthancDICOMwebClient("http://localhost:8042/dicom-web")
print(client.push_dicom_directory(dwi_dir))
```

---

## 4. Trigger PACS-to-RTSTRUCT Roundtrip Inference

### Option A — Via CLI (`WADO-RS` -> `ConformalIVIMDeployApp` -> `STOW-RS`)

```bash
conformal-ivim pacs-roundtrip \
  --orthanc-url http://localhost:8042/dicom-web \
  --study-uid "<StudyInstanceUID>" \
  --series-uid "<SeriesInstanceUID>" \
  --work-dir ./pacs_work
```

### Option B — Via Containerized MONAI Application Package (MAP)

```bash
docker compose --profile map build conformal-ivim-map
docker compose --profile map run --rm conformal-ivim-map -i /var/monai/input -o /var/monai/output
```

---

## 5. Inspect Outputs in Orthanc & Verify `AuditAttestation`

1. Open `http://localhost:8042` and locate the study (`conformalIVIM Synthetic Multi-b DWI`).
2. Confirm the new derived series attached to the same `StudyInstanceUID` and `FrameOfReferenceUID`:
   - `conformalIVIM D_map`
   - `conformalIVIM Dstar_map`
   - `conformalIVIM f_map`
   - `conformalIVIM D_ci_width`
   - `conformalIVIM Uncertainty & OOD RTSTRUCT` (`Modality="RTSTRUCT"`)
3. Inspect the timestamped `audit_log_<timestamp>.json` in `./data/output` (or `./pacs_work/output_map`):
   - Confirm `attestation.input_sha256` and `attestation.report_sha256` are present (64-char SHA-256 hex digests).
   - Review `inference_seconds`, `ood_fraction`, `cohort_shift_fires`, and `audit_report.status` (`PASS` / `WARN` / `HALT`).
