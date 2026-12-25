"""MONAI Deploy App SDK pipeline (``ConformalIVIMDeployApp``) with lightweight fallback runner."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from conformal_ivim import __version__
from conformal_ivim.audit import (
    SUITE_I_NAME,
    AuditAttestation,
    AuditReport,
    StatusLiteral,
    compute_input_sha256,
    compute_platform_fingerprint,
    compute_report_sha256,
)
from conformal_ivim.conformal import ConformalIVIM
from conformal_ivim.deploy.dicom_dwi import MultiBDICOMVolume, load_multib_dicom_series
from conformal_ivim.deploy.dicom_writers import (
    write_dicom_parametric_maps,
    write_rtstruct_contours,
)
from conformal_ivim.estimators import IVIMQuantileRegressor
from conformal_ivim.forward import simulate_ivim_signal
from conformal_ivim.monitor import DeploymentValidityMonitor, extract_observable_features
from conformal_ivim.ood import VoxelOODDetector

try:
    from monai.deploy.core import (  # type: ignore[import-not-found]
        Application as _MonaiApplication,
        DataPath as _MonaiDataPath,
        ExecutionContext as _MonaiExecutionContext,
        InputContext as _MonaiInputContext,
        IOType as _MonaiIOType,
        Operator as _MonaiOperator,
        OutputContext as _MonaiOutputContext,
    )
    import monai.deploy.core as _md  # type: ignore[import-not-found]

    HAS_MONAI_DEPLOY = True
except ImportError:
    HAS_MONAI_DEPLOY = False
    _md = None

    class _MonaiDataPath:  # type: ignore[no-redef]
        def __init__(self, path: Path | str) -> None:
            self.path = Path(path)

    class _MonaiOperator:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def compute(self, op_input: Any, op_output: Any, context: Any) -> None:
            raise NotImplementedError

    class _MonaiApplication:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._flows: list[tuple[Any, Any]] = []

        def add_flow(self, src: Any, dst: Any, io_map: Any = None) -> None:
            self._flows.append((src, dst))

        def compose(self) -> None:
            pass

    _MonaiExecutionContext = Any
    _MonaiInputContext = Any
    _MonaiOutputContext = Any
    _MonaiIOType = None


class _MemoryIOContext:
    """Lightweight in-memory IO context mirroring MONAI Deploy InputContext/OutputContext."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._store: dict[str, Any] = dict(initial or {})

    def get(self, label: str = "") -> Any:
        if label in self._store:
            return self._store[label]
        if len(self._store) == 1:
            return next(iter(self._store.values()))
        raise KeyError(f"IO label {label!r} not found in {list(self._store.keys())}")

    def set(self, value: Any, label: str = "") -> None:
        self._store[label] = value


def _maybe_md_decorator(decorator_fn: Any):
    """Apply a MONAI Deploy decorator only when monai-deploy-app-sdk is installed."""
    if HAS_MONAI_DEPLOY and decorator_fn is not None:
        return decorator_fn
    return lambda cls: cls


@_maybe_md_decorator(_md.input("dicom_dir", _MonaiDataPath, _MonaiIOType.DISK) if HAS_MONAI_DEPLOY else None)
@_maybe_md_decorator(_md.output("volume", MultiBDICOMVolume, _MonaiIOType.IN_MEMORY) if HAS_MONAI_DEPLOY else None)
class MultiBDICOMLoaderOperator(_MonaiOperator):
    """MONAI Deploy operator that ingests a multi-b DICOM DWI directory into ``MultiBDICOMVolume``."""

    def compute(
        self,
        op_input: _MonaiInputContext,
        op_output: _MonaiOutputContext,
        context: _MonaiExecutionContext,
    ) -> None:
        raw_in = op_input.get("dicom_dir")
        dicom_dir = Path(raw_in.path) if hasattr(raw_in, "path") else Path(raw_in)
        volume = load_multib_dicom_series(dicom_dir)
        op_output.set(volume, "volume")


@_maybe_md_decorator(_md.input("volume", MultiBDICOMVolume, _MonaiIOType.IN_MEMORY) if HAS_MONAI_DEPLOY else None)
@_maybe_md_decorator(_md.output("inference_bundle", dict, _MonaiIOType.IN_MEMORY) if HAS_MONAI_DEPLOY else None)
class ConformalIVIMInferenceOperator(_MonaiOperator):
    """MONAI Deploy operator running CQR conformal intervals, VoxelOODDetector, and shift gating."""

    def __init__(
        self,
        *args: Any,
        alpha: float = 0.10,
        ood_alpha: float = 0.05,
        monitor_fpr: float = 0.05,
        high_uncertainty_percentile: float = 85.0,
        n_train: int = 240,
        n_cal: int = 180,
        reference_snr: float = 30.0,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.alpha = float(alpha)
        self.ood_alpha = float(ood_alpha)
        self.monitor_fpr = float(monitor_fpr)
        self.high_uncertainty_percentile = float(high_uncertainty_percentile)
        self.n_train = int(n_train)
        self.n_cal = int(n_cal)
        self.reference_snr = float(reference_snr)
        self.seed = int(seed)

    def compute(
        self,
        op_input: _MonaiInputContext,
        op_output: _MonaiOutputContext,
        context: _MonaiExecutionContext,
    ) -> None:
        t0 = time.perf_counter()
        volume: MultiBDICOMVolume = op_input.get("volume")
        spatial_shape = volume.signals.shape[:3]
        b_arr = np.asarray(volume.bvalues, dtype=np.float64)

        flat_sig = volume.signals.reshape(-1, b_arr.size)
        b0_idx = int(np.argmin(b_arr))
        s0_vox = np.maximum(flat_sig[:, b0_idx : b0_idx + 1], 1e-6)
        flat_norm = flat_sig / s0_vox

        # Deterministic PCG64 reference training & calibration draws matching protocol b-values
        rng = np.random.Generator(np.random.PCG64(self.seed))

        def _sample_ref(n: int) -> tuple[np.ndarray, np.ndarray]:
            d = rng.uniform(0.5e-3, 3.0e-3, size=n)
            ds = rng.uniform(10.0e-3, 100.0e-3, size=n)
            f = rng.uniform(0.05, 0.40, size=n)
            y = np.column_stack([d, ds, f])
            x = simulate_ivim_signal(
                b_arr, D=d, Dstar=ds, f=f, snr=self.reference_snr, noise="rician", rng=rng
            )
            return x, y

        X_tr, Y_tr = _sample_ref(self.n_train)
        X_cal, Y_cal = _sample_ref(self.n_cal)

        # 1. ConformalIVIM (CQR) vectorized point estimates + calibrated (1 - alpha) intervals
        qr = IVIMQuantileRegressor(
            quantile_levels=(self.alpha / 2.0, 1.0 - self.alpha / 2.0),
            max_iter=80,
            random_state=self.seed,
        )
        cp = ConformalIVIM(
            estimator=qr,
            method="cqr",
            alpha=self.alpha,
            b=b_arr,
            random_state=self.seed,
        )
        cp.fit_calibrate(X_tr, Y_tr, X_cal, Y_cal)
        lo_flat, hi_flat = cp.predict_interval(flat_norm)
        point_flat = 0.5 * (lo_flat + hi_flat)

        # 2. Single-voxel conformal OOD screening
        ood_det = VoxelOODDetector(
            alpha_ood=self.ood_alpha,
            b=b_arr,
            seed=self.seed,
        ).fit(X_cal, b=b_arr)
        ood_res = ood_det.predict_ood(flat_norm, b=b_arr)
        ood_mask_flat = np.asarray(ood_res["ood_mask"], dtype=bool)
        ood_fraction = float(ood_res["ood_fraction"])

        # Conservatively widen intervals on flagged OOD voxels
        adj = ood_det.adjust_intervals(
            lo_flat, hi_flat, ood_mask_flat, nominal_alpha=self.alpha
        )
        lo_adj = np.asarray(adj["lower"], dtype=np.float64)
        hi_adj = np.asarray(adj["upper"], dtype=np.float64)
        d_ci_width_flat = hi_adj[:, 0] - lo_adj[:, 0]

        # 3. Label-free cohort-level deployment shift gating
        _, cal_feat, cal_resid = extract_observable_features(X_cal, b=b_arr)
        # Subsample up to 400 voxels deterministically for fast cohort shift gating
        n_vox = flat_norm.shape[0]
        if n_vox > 400:
            sub_idx = rng.choice(n_vox, size=400, replace=False)
            test_sub = flat_norm[sub_idx]
        else:
            test_sub = flat_norm
        _, te_feat, te_resid = extract_observable_features(test_sub, b=b_arr)
        mon = DeploymentValidityMonitor(
            fpr=self.monitor_fpr,
            n_null=150,
            seed=self.seed,
        ).fit(cal_feat, cal_resid)
        shift_report = mon.evaluate(te_feat, te_resid)

        inference_seconds = float(time.perf_counter() - t0)

        # Reshape spatial 3D maps and binary masks
        d_map = point_flat[:, 0].reshape(spatial_shape)
        dstar_map = point_flat[:, 1].reshape(spatial_shape)
        f_map = point_flat[:, 2].reshape(spatial_shape)
        d_ci_width_map = d_ci_width_flat.reshape(spatial_shape)
        ood_mask_3d = ood_mask_flat.reshape(spatial_shape)

        finite_w = d_ci_width_map[np.isfinite(d_ci_width_map)]
        if finite_w.size > 0:
            w_thresh = float(np.percentile(finite_w, self.high_uncertainty_percentile))
            high_unc_mask_3d = (~np.isfinite(d_ci_width_map)) | (d_ci_width_map >= w_thresh)
        else:
            w_thresh = float("inf")
            high_unc_mask_3d = np.ones(spatial_shape, dtype=bool)

        # Build standardized AuditReport + cryptographic AuditAttestation
        hotelling_p = float(shift_report["maha"]["hotelling_p"])
        cohort_shift_fires = bool(shift_report["fires"])
        if not cohort_shift_fires and ood_fraction <= 0.15:
            status: StatusLiteral = "PASS"
            verdict = (
                f"CLINICAL_MAP_OK: ood_fraction={ood_fraction:.3f}, "
                f"Hotelling p={hotelling_p:.3f}, latency={inference_seconds:.2f}s."
            )
        elif ood_fraction <= 0.35:
            status = "WARN"
            verdict = (
                f"SHIFT_OR_OOD_DETECTED: ood_fraction={ood_fraction:.3f}, "
                f"cohort_shift_fires={cohort_shift_fires}, Hotelling p={hotelling_p:.3e}."
            )
        else:
            status = "HALT"
            verdict = (
                f"HIGH_OOD_CORRUPTION: ood_fraction={ood_fraction:.3f} exceeds clinical gate "
                f"(cohort_shift_fires={cohort_shift_fires})."
            )

        stage_role = "Stage 2 Clinical MAP: CQR Conformal Inference, Voxel OOD & Shift Gate"
        metrics_dict: dict[str, float | int | str | bool] = {
            "n_voxels": int(n_vox),
            "n_bvalues": int(b_arr.size),
            "ood_fraction": round(ood_fraction, 6),
            "ood_voxel_count": int(np.sum(ood_mask_3d)),
            "high_uncertainty_voxel_count": int(np.sum(high_unc_mask_3d)),
            "median_D_ci_width": round(float(np.median(finite_w)) if finite_w.size else 0.0, 8),
            "d_ci_width_threshold": round(w_thresh, 8) if np.isfinite(w_thresh) else "inf",
            "cohort_shift_fires": cohort_shift_fires,
            "hotelling_t2_p_value": round(hotelling_p, 6),
            "monitor_auc": round(float(shift_report["auc"]), 6),
        }
        thresholds_dict: dict[str, float | int | str] = {
            "nominal_coverage": round(1.0 - self.alpha, 4),
            "ood_alpha": self.ood_alpha,
            "monitor_fpr": self.monitor_fpr,
            "high_uncertainty_percentile": self.high_uncertainty_percentile,
        }
        core_payload = {
            "package": "conformal-ivim",
            "version": __version__,
            "suite": SUITE_I_NAME,
            "stage_role": stage_role,
            "status": status,
            "verdict": verdict,
            "metrics": metrics_dict,
            "thresholds": thresholds_dict,
            "seed": self.seed,
        }
        attestation = AuditAttestation(
            input_sha256=compute_input_sha256(volume.signals),
            report_sha256=compute_report_sha256(core_payload),
            platform_fingerprint=compute_platform_fingerprint(),
        )
        audit_report = AuditReport(
            package="conformal-ivim",
            version=__version__,
            suite=SUITE_I_NAME,
            stage_role=stage_role,
            status=status,
            verdict=verdict,
            metrics=metrics_dict,
            thresholds=thresholds_dict,
            seed=self.seed,
            attestation=attestation,
        )

        bundle = {
            "volume": volume,
            "maps_dict": {
                "D_map": d_map,
                "Dstar_map": dstar_map,
                "f_map": f_map,
                "D_ci_width": d_ci_width_map,
            },
            "masks_dict": {
                "OOD_Voxel_Alert": ood_mask_3d,
                "High_Uncertainty_D_CI": high_unc_mask_3d,
            },
            "inference_seconds": inference_seconds,
            "ood_fraction": ood_fraction,
            "shift_report": shift_report,
            "audit_report": audit_report,
        }
        op_output.set(bundle, "inference_bundle")


@_maybe_md_decorator(_md.input("inference_bundle", dict, _MonaiIOType.IN_MEMORY) if HAS_MONAI_DEPLOY else None)
@_maybe_md_decorator(_md.output("output_dir", _MonaiDataPath, _MonaiIOType.DISK) if HAS_MONAI_DEPLOY else None)
class ClinicalDICOMExportOperator(_MonaiOperator):
    """MONAI Deploy operator exporting Parametric Maps, RTSTRUCT contours, and audit log."""

    def compute(
        self,
        op_input: _MonaiInputContext,
        op_output: _MonaiOutputContext,
        context: _MonaiExecutionContext,
    ) -> None:
        bundle: dict[str, Any] = op_input.get("inference_bundle")
        volume: MultiBDICOMVolume = bundle["volume"]
        maps_dict: dict[str, np.ndarray] = bundle["maps_dict"]
        masks_dict: dict[str, np.ndarray] = bundle["masks_dict"]
        audit_report: AuditReport = bundle["audit_report"]

        if hasattr(op_output, "get"):
            try:
                raw_out = op_output.get("output_dir")
                output_dir = Path(raw_out.path) if hasattr(raw_out, "path") else Path(raw_out)
            except Exception:
                output_dir = Path("/var/monai/output")
        else:
            output_dir = Path("/var/monai/output")
        output_dir.mkdir(parents=True, exist_ok=True)

        pmap_paths = write_dicom_parametric_maps(output_dir, maps_dict, volume)
        rtstruct_path = write_rtstruct_contours(output_dir, masks_dict, volume)

        now_utc = datetime.now(timezone.utc)
        iso_ts = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        file_ts = now_utc.strftime("%Y%m%dT%H%M%SZ")
        audit_log_path = output_dir / f"audit_log_{file_ts}.json"

        audit_payload = {
            "timestamp_utc": iso_ts,
            "StudyInstanceUID": volume.study_instance_uid,
            "SeriesInstanceUID": volume.series_instance_uid,
            "FrameOfReferenceUID": volume.frame_of_reference_uid,
            "inference_seconds": round(float(bundle["inference_seconds"]), 6),
            "ood_fraction": round(float(bundle["ood_fraction"]), 6),
            "cohort_shift_fires": bool(bundle["shift_report"]["fires"]),
            "parametric_map_count": len(pmap_paths),
            "parametric_map_files": [p.name for p in pmap_paths],
            "rtstruct_file": rtstruct_path.name,
            "audit_report": audit_report.to_dict(),
            "attestation": (
                audit_report.attestation.to_dict()
                if audit_report.attestation is not None
                else None
            ),
        }
        audit_log_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

        export_result = {
            "output_dir": output_dir,
            "parametric_map_paths": pmap_paths,
            "rtstruct_path": rtstruct_path,
            "audit_log_path": audit_log_path,
            "inference_seconds": float(bundle["inference_seconds"]),
            "ood_fraction": float(bundle["ood_fraction"]),
            "shift_report": bundle["shift_report"],
            "audit_report": audit_report,
        }
        if isinstance(op_output, _MemoryIOContext):
            op_output.set(export_result, "export_result")


class ConformalIVIMDeployApp(_MonaiApplication):
    """MONAI Deploy App SDK DAG wiring multi-b DWI ingest -> CQR/OOD inference -> DICOM/RTSTRUCT export."""

    def __init__(
        self,
        *args: Any,
        alpha: float = 0.10,
        ood_alpha: float = 0.05,
        seed: int = 42,
        n_train: int = 240,
        n_cal: int = 180,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.alpha = float(alpha)
        self.ood_alpha = float(ood_alpha)
        self.seed = int(seed)
        self.n_train = int(n_train)
        self.n_cal = int(n_cal)

    def compose(self) -> None:
        loader = MultiBDICOMLoaderOperator()
        infer = ConformalIVIMInferenceOperator(
            alpha=self.alpha,
            ood_alpha=self.ood_alpha,
            seed=self.seed,
            n_train=self.n_train,
            n_cal=self.n_cal,
        )
        exporter = ClinicalDICOMExportOperator()
        self.add_flow(loader, infer, {"volume": "volume"})
        self.add_flow(infer, exporter, {"inference_bundle": "inference_bundle"})

    def run_local(self, input_dir: Path | str, output_dir: Path | str) -> dict[str, Any]:
        """Execute the 3-operator DAG directly in Python (works with or without MONAI runtime)."""
        in_path = Path(input_dir)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        loader = MultiBDICOMLoaderOperator()
        infer = ConformalIVIMInferenceOperator(
            alpha=self.alpha,
            ood_alpha=self.ood_alpha,
            seed=self.seed,
            n_train=self.n_train,
            n_cal=self.n_cal,
        )
        exporter = ClinicalDICOMExportOperator()

        ctx_load_in = _MemoryIOContext({"dicom_dir": _MonaiDataPath(in_path)})
        ctx_load_out = _MemoryIOContext()
        loader.compute(ctx_load_in, ctx_load_out, None)

        ctx_inf_out = _MemoryIOContext()
        infer.compute(ctx_load_out, ctx_inf_out, None)

        ctx_exp_out = _MemoryIOContext({"output_dir": _MonaiDataPath(out_path)})
        exporter.compute(ctx_inf_out, ctx_exp_out, None)

        return ctx_exp_out.get("export_result")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="conformal-ivim-map",
        description="Run the ConformalIVIMDeployApp MONAI Application Package (MAP).",
    )
    parser.add_argument(
        "-i",
        "--input",
        default="/var/monai/input",
        help="Input directory containing multi-b DICOM DWI slices (default: /var/monai/input).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="/var/monai/output",
        help="Output directory for Parametric Maps, RTSTRUCT, and audit log (default: /var/monai/output).",
    )
    parser.add_argument("--alpha", type=float, default=0.10, help="Conformal miscoverage level.")
    parser.add_argument("--ood-alpha", type=float, default=0.05, help="Per-voxel OOD alpha.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PCG64 seed.")
    args = parser.parse_args(argv)

    app = ConformalIVIMDeployApp(alpha=args.alpha, ood_alpha=args.ood_alpha, seed=args.seed)
    res = app.run_local(args.input, args.output)
    print(
        f"Completed ConformalIVIMDeployApp in {res['inference_seconds']:.2f}s | "
        f"OOD={res['ood_fraction']:.3f} | RTSTRUCT={res['rtstruct_path']} | "
        f"Audit={res['audit_log_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))


__all__ = [
    "HAS_MONAI_DEPLOY",
    "MultiBDICOMLoaderOperator",
    "ConformalIVIMInferenceOperator",
    "ClinicalDICOMExportOperator",
    "ConformalIVIMDeployApp",
]
