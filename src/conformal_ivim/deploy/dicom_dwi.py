"""Multi-b DICOM DWI series parser and 100% PHI-free synthetic DICOM generator."""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from conformal_ivim.forward import simulate_ivim_signal

_DEPLOY_IMPORT_ERR = (
    "Install conformal-ivim[deploy] for MONAI Deploy / DICOMweb support"
)

MR_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.4"


def _require_pydicom():
    try:
        import pydicom  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(_DEPLOY_IMPORT_ERR) from exc
    return pydicom


def _deterministic_uid(seed: int, *parts: Any) -> str:
    """Create a deterministic, standards-compliant 2.25.<128-bit int> DICOM UID."""
    h = hashlib.sha256(
        "|".join([str(int(seed)), *(str(p) for p in parts)]).encode("utf-8")
    ).digest()
    val = int.from_bytes(h[:16], byteorder="big", signed=False)
    return f"2.25.{val}"


@dataclass
class MultiBDICOMVolume:
    """Parsed 4D multi-b DICOM DWI volume with spatial affine and reference headers."""

    signals: np.ndarray  # (X, Y, Z, B) float64
    bvalues: np.ndarray  # (B,) float64 sorted ascending
    affine: np.ndarray  # (4, 4) float64 mapping voxel (r, c, z, 1) -> (x, y, z, 1) mm
    study_instance_uid: str
    series_instance_uid: str
    frame_of_reference_uid: str
    pixel_spacing: tuple[float, float] = (1.5, 1.5)
    image_orientation_patient: tuple[float, float, float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    slice_thickness: float = 4.0
    slice_positions: list[tuple[float, float, float]] = field(default_factory=list)
    slice_sop_instance_uids: list[str] = field(default_factory=list)
    slice_sop_class_uid: str = MR_IMAGE_STORAGE_UID
    reference_headers: list[Any] = field(default_factory=list)


def _coerce_bvalue(raw: Any, *, ge_private: bool = False) -> float | None:
    """Coerce a DICOM tag value (numeric, string, bytes, or sequence) to float b-value."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) or (
        hasattr(raw, "__iter__") and not isinstance(raw, (str, bytes, bytearray))
    ):
        seq = list(raw)
        if not seq:
            return None
        raw = seq[0]
    if isinstance(raw, (bytes, bytearray)):
        # Try ASCII text first (e.g., Siemens IS/DS or GE backslash-delimited)
        try:
            text = raw.decode("ascii", errors="strict").strip("\x00 ").split("\\")[0]
            val = float(text)
            return float(val % 100000) if (ge_private and val >= 100000) else val
        except (UnicodeDecodeError, ValueError):
            pass
        if len(raw) == 4:
            val = float(struct.unpack("<f", raw)[0])
            if np.isfinite(val) and 0.0 <= val <= 10000.0:
                return val
            val_i = float(struct.unpack("<i", raw)[0])
            return float(val_i % 100000) if (ge_private and val_i >= 100000) else val_i
        if len(raw) == 8:
            val = float(struct.unpack("<d", raw)[0])
            if np.isfinite(val) and 0.0 <= val <= 10000.0:
                return val
        return None
    try:
        val = float(str(raw).strip().split("\\")[0])
    except (ValueError, TypeError):
        return None
    if not np.isfinite(val):
        return None
    if ge_private and val >= 100000:
        val = float(int(val) % 100000)
    return val


def extract_diffusion_bvalue(ds: Any) -> float:
    """Extract diffusion b-value (s/mm^2) from standard or vendor-specific DICOM tags.

    Checks:
      1. Standard ``(0018, 9087)`` ``DiffusionBValue`` (top-level or functional groups)
      2. Siemens private ``(0019, 100c)``
      3. GE private ``(0043, 1039)``
      4. Philips private ``(2001, 1003)``
    """
    # 1. Standard DICOM (0018, 9087)
    if (0x0018, 0x9087) in ds:
        val = _coerce_bvalue(ds[(0x0018, 0x9087)].value)
        if val is not None:
            return val

    # Check Enhanced MR Functional Groups if present
    for seq_tag in ("PerFrameFunctionalGroupsSequence", "SharedFunctionalGroupsSequence"):
        seq = getattr(ds, seq_tag, None)
        if seq:
            for item in seq:
                mr_diff = getattr(item, "MRDiffusionSequence", None)
                if mr_diff and len(mr_diff) > 0 and (0x0018, 0x9087) in mr_diff[0]:
                    val = _coerce_bvalue(mr_diff[0][(0x0018, 0x9087)].value)
                    if val is not None:
                        return val

    # 2. Siemens private (0019, 100c)
    if (0x0019, 0x100C) in ds:
        val = _coerce_bvalue(ds[(0x0019, 0x100C)].value)
        if val is not None:
            return val

    # 3. GE private (0043, 1039)
    if (0x0043, 0x1039) in ds:
        val = _coerce_bvalue(ds[(0x0043, 0x1039)].value, ge_private=True)
        if val is not None:
            return val

    # 4. Philips private (2001, 1003)
    if (0x2001, 0x1003) in ds:
        val = _coerce_bvalue(ds[(0x2001, 0x1003)].value)
        if val is not None:
            return val

    raise ValueError(
        "Could not locate diffusion b-value tag in DICOM slice "
        "(checked (0018,9087), Siemens (0019,100c), GE (0043,1039), Philips (2001,1003))."
    )


def _build_dicom_affine(
    origin: np.ndarray,
    iop: Sequence[float],
    pixel_spacing: Sequence[float],
    slice_step: np.ndarray,
) -> np.ndarray:
    """Build 4x4 affine mapping voxel indices ``(row, col, slice, 1)`` to DICOM LPS mm.

    In DICOM:
      - ``ImageOrientationPatient = [row_dir_x, row_dir_y, row_dir_z, col_dir_x, col_dir_y, col_dir_z]``
        where ``row_dir`` points along increasing column index (axis 1) and
        ``col_dir`` points along increasing row index (axis 0).
      - ``PixelSpacing = [row_spacing, col_spacing]``.
    """
    row_dir = np.asarray(iop[:3], dtype=np.float64)
    col_dir = np.asarray(iop[3:6], dtype=np.float64)
    row_sp, col_sp = float(pixel_spacing[0]), float(pixel_spacing[1])

    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = col_dir * row_sp  # axis 0 (row / X)
    affine[:3, 1] = row_dir * col_sp  # axis 1 (col / Y)
    affine[:3, 2] = np.asarray(slice_step, dtype=np.float64)  # axis 2 (slice / Z)
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)
    return affine


def load_multib_dicom_series(dicom_dir: Path | str) -> MultiBDICOMVolume:
    """Load a directory of multi-b DWI DICOM slices into a 4D ``MultiBDICOMVolume``.

    Sorts slices spatially along the slice normal (derived from
    ``ImageOrientationPatient`` and ``ImagePositionPatient``) and ascending by
    ``b``-value, returning ``signals`` with shape ``(X, Y, Z, B)``.
    """
    pydicom = _require_pydicom()
    root = Path(dicom_dir)
    if not root.exists():
        raise FileNotFoundError(f"DICOM directory does not exist: {root}")

    dcm_paths = sorted(p for p in root.rglob("*.dcm") if p.is_file())
    if not dcm_paths:
        dcm_paths = sorted(p for p in root.rglob("*") if p.is_file())
    if not dcm_paths:
        raise ValueError(f"No DICOM files found in {root}")

    records: list[dict[str, Any]] = []
    for path in dcm_paths:
        try:
            ds = pydicom.dcmread(str(path), force=False)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue

        bval = extract_diffusion_bvalue(ds)
        px = np.asarray(ds.pixel_array, dtype=np.float64)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        if np.isfinite(slope) and slope != 0.0:
            px = px * slope + (intercept if np.isfinite(intercept) else 0.0)

        iop = tuple(float(v) for v in getattr(ds, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0]))
        ipp = tuple(float(v) for v in getattr(ds, "ImagePositionPatient", [0.0, 0.0, 0.0]))
        ps = tuple(float(v) for v in getattr(ds, "PixelSpacing", [1.0, 1.0]))
        row_dir = np.asarray(iop[:3], dtype=np.float64)
        col_dir = np.asarray(iop[3:6], dtype=np.float64)
        slice_normal = np.cross(row_dir, col_dir)
        norm_len = float(np.linalg.norm(slice_normal))
        if norm_len > 0.0:
            slice_normal = slice_normal / norm_len
        slice_proj = float(np.dot(np.asarray(ipp, dtype=np.float64), slice_normal))

        records.append(
            {
                "ds": ds,
                "pixel": px,
                "bval": float(bval),
                "ipp": ipp,
                "iop": iop,
                "ps": ps,
                "slice_normal": slice_normal,
                "slice_proj": round(slice_proj, 3),
                "slice_thickness": float(getattr(ds, "SliceThickness", 1.0)),
                "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
                "sop_class_uid": str(getattr(ds, "SOPClassUID", MR_IMAGE_STORAGE_UID)),
            }
        )

    if not records:
        raise ValueError(f"No readable DWI DICOM image slices found in {root}")

    unique_projs = sorted({r["slice_proj"] for r in records})
    unique_bvals = sorted({round(r["bval"], 4) for r in records})
    proj_to_z = {p: i for i, p in enumerate(unique_projs)}
    b_to_idx = {b: i for i, b in enumerate(unique_bvals)}

    n_rows, n_cols = records[0]["pixel"].shape[:2]
    n_z = len(unique_projs)
    n_b = len(unique_bvals)

    volume = np.zeros((n_rows, n_cols, n_z, n_b), dtype=np.float64)
    seen = np.zeros((n_z, n_b), dtype=bool)
    ref_headers: list[Any] = [None] * n_z
    slice_positions: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n_z
    slice_sop_uids: list[str] = [""] * n_z

    for rec in records:
        if rec["pixel"].shape[:2] != (n_rows, n_cols):
            raise ValueError(
                f"Inconsistent slice matrix shape {rec['pixel'].shape[:2]} vs {(n_rows, n_cols)}"
            )
        zi = proj_to_z[rec["slice_proj"]]
        bi = b_to_idx[round(rec["bval"], 4)]
        volume[:, :, zi, bi] = rec["pixel"]
        seen[zi, bi] = True
        if ref_headers[zi] is None or bi == 0:
            ref_headers[zi] = rec["ds"]
            slice_positions[zi] = rec["ipp"]
            slice_sop_uids[zi] = rec["sop_uid"]

    if not np.all(seen):
        missing = int(np.sum(~seen))
        raise ValueError(
            f"Incomplete multi-b DICOM grid: missing {missing} of {n_z * n_b} (slice, b-value) frames."
        )

    ref0 = ref_headers[0]
    iop0 = tuple(float(v) for v in getattr(ref0, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0]))
    ps0 = tuple(float(v) for v in getattr(ref0, "PixelSpacing", [1.0, 1.0]))
    thickness0 = float(getattr(ref0, "SliceThickness", 1.0))

    origin = np.asarray(slice_positions[0], dtype=np.float64)
    if n_z >= 2:
        slice_step = np.asarray(slice_positions[1], dtype=np.float64) - origin
    else:
        row_dir = np.asarray(iop0[:3], dtype=np.float64)
        col_dir = np.asarray(iop0[3:6], dtype=np.float64)
        normal = np.cross(row_dir, col_dir)
        norm_len = float(np.linalg.norm(normal))
        slice_step = (normal / norm_len if norm_len > 0.0 else np.array([0.0, 0.0, 1.0])) * thickness0

    affine = _build_dicom_affine(origin, iop0, ps0, slice_step)

    return MultiBDICOMVolume(
        signals=volume,
        bvalues=np.asarray(unique_bvals, dtype=np.float64),
        affine=affine,
        study_instance_uid=str(getattr(ref0, "StudyInstanceUID", "")),
        series_instance_uid=str(getattr(ref0, "SeriesInstanceUID", "")),
        frame_of_reference_uid=str(getattr(ref0, "FrameOfReferenceUID", "")),
        pixel_spacing=(float(ps0[0]), float(ps0[1])),
        image_orientation_patient=(
            float(iop0[0]),
            float(iop0[1]),
            float(iop0[2]),
            float(iop0[3]),
            float(iop0[4]),
            float(iop0[5]),
        ),
        slice_thickness=thickness0,
        slice_positions=slice_positions,
        slice_sop_instance_uids=slice_sop_uids,
        slice_sop_class_uid=str(getattr(ref0, "SOPClassUID", MR_IMAGE_STORAGE_UID)),
        reference_headers=ref_headers,
    )


def generate_synthetic_multib_dicom_series(
    output_dir: Path | str,
    shape: tuple[int, int, int] = (32, 32, 8),
    bvalues: Sequence[float] = (0, 20, 50, 100, 200, 400, 800),
    snr: float = 30.0,
    seed: int = 42,
) -> Path:
    """Generate a 100% PHI-free synthetic multi-b DICOM DWI series.

    Includes:
      - Realistic background parenchyma (``D ~ 1.2e-3``, ``D* ~ 30e-3``, ``f ~ 0.18``)
      - Planted central tumor ROI (restricted ``D ~ 0.65e-3``, elevated ``D* ~ 65e-3``, ``f ~ 0.28``)
      - Planted corrupted/OOD artifact patch (severe non-physical signal rebound & RF spike)

    Returns the output directory containing ``Z * B`` DICOM ``.dcm`` files.
    """
    pydicom = _require_pydicom()
    from pydicom.dataset import FileDataset, FileMetaDataset  # type: ignore[import-not-found]
    from pydicom.uid import ExplicitVRLittleEndian  # type: ignore[import-not-found]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    nx, ny, nz = (int(shape[0]), int(shape[1]), int(shape[2]))
    b_arr = np.asarray(sorted(float(b) for b in bvalues), dtype=np.float64)
    n_b = int(b_arr.size)
    if nx < 8 or ny < 8 or nz < 1 or n_b < 4:
        raise ValueError(
            f"Expected shape >= (8, 8, 1) and at least 4 b-values; got shape={shape}, len(bvalues)={n_b}."
        )

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n_vox = nx * ny * nz

    # Base parenchyma parameters
    D_vol = np.clip(rng.normal(1.25e-3, 0.12e-3, size=(nx, ny, nz)), 0.6e-3, 2.5e-3)
    Dstar_vol = np.clip(rng.normal(32.0e-3, 5.0e-3, size=(nx, ny, nz)), 12.0e-3, 85.0e-3)
    f_vol = np.clip(rng.normal(0.18, 0.03, size=(nx, ny, nz)), 0.06, 0.35)
    snr_vol = np.full((nx, ny, nz), float(snr), dtype=np.float64)

    # Planted central tumor ROI (restricted diffusion + hypervascular perfusion)
    gx, gy, gz = np.ogrid[:nx, :ny, :nz]
    cx, cy, cz = nx / 2.0, ny / 2.0, nz / 2.0
    rx, ry, rz = max(2.5, nx * 0.22), max(2.5, ny * 0.22), max(1.5, nz * 0.35)
    tumor_mask = (
        ((gx - cx) / rx) ** 2 + ((gy - cy) / ry) ** 2 + ((gz - cz) / rz) ** 2
    ) <= 1.0
    D_vol[tumor_mask] = np.clip(
        rng.normal(0.65e-3, 0.07e-3, size=int(np.sum(tumor_mask))), 0.35e-3, 1.0e-3
    )
    Dstar_vol[tumor_mask] = np.clip(
        rng.normal(68.0e-3, 8.0e-3, size=int(np.sum(tumor_mask))), 35.0e-3, 95.0e-3
    )
    f_vol[tumor_mask] = np.clip(
        rng.normal(0.29, 0.03, size=int(np.sum(tumor_mask))), 0.15, 0.40
    )
    snr_vol[tumor_mask] = max(12.0, float(snr) * 0.70)

    # Simulate unit-S0 Rician DWI signals and scale to clinical MR intensity (S0 ~ 1000)
    sig_flat = simulate_ivim_signal(
        b_arr,
        D=D_vol.ravel(),
        Dstar=Dstar_vol.ravel(),
        f=f_vol.ravel(),
        S0=np.full(n_vox, 1000.0, dtype=np.float64),
        snr=snr_vol.ravel(),
        noise="rician",
        rng=rng,
    )
    sig_4d = sig_flat.reshape((nx, ny, nz, n_b))

    # Plant a localized corrupted/OOD artifact patch (RF spike + non-physical signal rebound)
    ox0, ox1 = max(1, nx // 8), min(nx - 1, max(1, nx // 8) + max(3, nx // 6))
    oy0, oy1 = max(1, ny // 8), min(ny - 1, max(1, ny // 8) + max(3, ny // 6))
    oz0, oz1 = max(0, nz // 4), min(nz, max(0, nz // 4) + max(2, nz // 2))
    ood_patch_shape = (ox1 - ox0, oy1 - oy0, oz1 - oz0)
    if all(d > 0 for d in ood_patch_shape):
        # Create an unmistakable non-physical rebound & RF intensity spike at higher b-values
        sig_4d[ox0:ox1, oy0:oy1, oz0:oz1, 0] = 950.0 + rng.normal(0.0, 20.0, size=ood_patch_shape)
        if n_b >= 3:
            sig_4d[ox0:ox1, oy0:oy1, oz0:oz1, 1] = 120.0 + rng.uniform(0.0, 30.0, size=ood_patch_shape)
            sig_4d[ox0:ox1, oy0:oy1, oz0:oz1, 2:] = (
                1750.0 + rng.uniform(0.0, 180.0, size=(*ood_patch_shape, n_b - 2))
            )

    sig_4d = np.clip(sig_4d, 0.0, None)
    max_sig = float(np.max(sig_4d))
    rescale_slope = max(max_sig / 60000.0, 1e-6)
    rescale_intercept = 0.0

    study_uid = _deterministic_uid(seed, "study")
    series_uid = _deterministic_uid(seed, "series")
    for_uid = _deterministic_uid(seed, "frame_of_reference")
    pixel_spacing = [1.5, 1.5]
    slice_thickness = 4.0
    iop = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    instance_num = 1
    for z in range(nz):
        ipp = [-24.0, -24.0, float(z) * slice_thickness]
        for bi, bval in enumerate(b_arr):
            sop_uid = _deterministic_uid(seed, "sop", z, bi)

            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE_UID
            file_meta.MediaStorageSOPInstanceUID = sop_uid
            file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = _deterministic_uid(seed, "impl")

            fname = out_path / f"dwi_z{z:03d}_b{int(round(bval)):04d}.dcm"
            ds = FileDataset(str(fname), {}, file_meta=file_meta, preamble=b"\x00" * 128)

            # 100% PHI-free synthetic metadata
            ds.PatientName = "SYNTHETIC^PHANTOM"
            ds.PatientID = f"CONFORMAL_IVIM_SYNTH_{int(seed)}"
            ds.PatientBirthDate = ""
            ds.PatientSex = "O"

            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = series_uid
            ds.FrameOfReferenceUID = for_uid
            ds.SOPClassUID = MR_IMAGE_STORAGE_UID
            ds.SOPInstanceUID = sop_uid

            ds.Modality = "MR"
            ds.SeriesNumber = 101
            ds.InstanceNumber = instance_num
            ds.StudyDescription = "conformalIVIM Synthetic Multi-b DWI"
            ds.SeriesDescription = "Multi-b IVIM DWI Synthetic Phantom"
            ds.ImageType = ["ORIGINAL", "PRIMARY", "DIFFUSION", "NONE"]
            ds.StudyDate = "20260101"
            ds.StudyTime = "000000"

            ds.Rows = nx
            ds.Columns = ny
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 0
            ds.PixelSpacing = pixel_spacing
            ds.SliceThickness = slice_thickness
            ds.ImagePositionPatient = ipp
            ds.ImageOrientationPatient = iop
            ds.SliceLocation = float(ipp[2])

            ds.RescaleSlope = float(rescale_slope)
            ds.RescaleIntercept = float(rescale_intercept)
            ds.DiffusionBValue = float(bval)

            raw_u16 = np.clip(
                np.round((sig_4d[:, :, z, bi] - rescale_intercept) / rescale_slope),
                0,
                65535,
            ).astype(np.uint16)
            ds.PixelData = raw_u16.tobytes()

            ds.save_as(str(fname), enforce_file_format=True)
            instance_num += 1

    return out_path


__all__ = [
    "MR_IMAGE_STORAGE_UID",
    "MultiBDICOMVolume",
    "extract_diffusion_bvalue",
    "load_multib_dicom_series",
    "generate_synthetic_multib_dicom_series",
]
