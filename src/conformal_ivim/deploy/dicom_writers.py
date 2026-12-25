"""DICOM Parametric Map and RTSTRUCT contour serialization for ``conformal-ivim``."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from conformal_ivim.deploy.dicom_dwi import MR_IMAGE_STORAGE_UID, MultiBDICOMVolume

_DEPLOY_IMPORT_ERR = (
    "Install conformal-ivim[deploy] for MONAI Deploy / DICOMweb support"
)

RTSTRUCT_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.3"
SECONDARY_CAPTURE_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.7"

DEFAULT_ROI_COLORS: dict[str, list[int]] = {
    "OOD_Voxel_Alert": [255, 69, 0],
    "High_Uncertainty_D_CI": [212, 175, 55],
}
_FALLBACK_COLORS: list[list[int]] = [
    [0, 191, 255],
    [50, 205, 50],
    [186, 85, 211],
    [255, 105, 180],
]


def _require_pydicom():
    try:
        import pydicom  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(_DEPLOY_IMPORT_ERR) from exc
    return pydicom


def _derived_uid(namespace: str, *parts: Any) -> str:
    """Create a deterministic 2.25.<128-bit int> DICOM UID from stable inputs."""
    h = hashlib.sha256(
        "|".join([namespace, *(str(p) for p in parts)]).encode("utf-8")
    ).digest()
    return f"2.25.{int.from_bytes(h[:16], byteorder='big', signed=False)}"


def _copy_phi_free_patient_attrs(ds: Any, ref_volume: MultiBDICOMVolume) -> None:
    """Copy non-identifying study/patient tags from reference headers (defaulting to synthetic)."""
    ref0 = ref_volume.reference_headers[0] if ref_volume.reference_headers else None
    ds.PatientName = str(getattr(ref0, "PatientName", "SYNTHETIC^PHANTOM"))
    ds.PatientID = str(getattr(ref0, "PatientID", "CONFORMAL_IVIM_SYNTH"))
    ds.PatientBirthDate = str(getattr(ref0, "PatientBirthDate", ""))
    ds.PatientSex = str(getattr(ref0, "PatientSex", "O"))
    ds.StudyDate = str(getattr(ref0, "StudyDate", "20260101"))
    ds.StudyTime = str(getattr(ref0, "StudyTime", "000000"))
    ds.StudyDescription = str(
        getattr(ref0, "StudyDescription", "conformalIVIM Quantitative DWI")
    )


def write_dicom_parametric_maps(
    output_dir: Path | str,
    maps_dict: Mapping[str, np.ndarray],
    ref_volume: MultiBDICOMVolume,
) -> list[Path]:
    """Serialize 3D quantitative IVIM maps into standards-compliant DICOM files.

    Preserves ``StudyInstanceUID``, ``FrameOfReferenceUID``,
    ``ImagePositionPatient``, ``ImageOrientationPatient``, and ``PixelSpacing``
    from ``ref_volume``. Encodes quantitative floating-point values into uint16
    pixel data with exact ``RescaleSlope`` / ``RescaleIntercept`` tags.
    """
    _require_pydicom()
    from pydicom.dataset import FileDataset, FileMetaDataset  # type: ignore[import-not-found]
    from pydicom.uid import ExplicitVRLittleEndian  # type: ignore[import-not-found]

    out_root = Path(output_dir) / "parametric_maps"
    out_root.mkdir(parents=True, exist_ok=True)

    expected_shape = ref_volume.signals.shape[:3]
    nx, ny, nz = expected_shape
    written: list[Path] = []

    for series_idx, (map_name, arr) in enumerate(maps_dict.items(), start=1):
        vol = np.asarray(arr, dtype=np.float64)
        if vol.shape != expected_shape:
            raise ValueError(
                f"Parametric map {map_name!r} shape {vol.shape} != reference spatial shape {expected_shape}."
            )

        finite_mask = np.isfinite(vol)
        clean = np.where(finite_mask, vol, 0.0)
        vmin = float(np.min(clean[finite_mask])) if np.any(finite_mask) else 0.0
        vmax = float(np.max(clean[finite_mask])) if np.any(finite_mask) else 1.0
        span = max(vmax - vmin, 1e-12)
        rescale_intercept = vmin
        rescale_slope = span / 65535.0

        series_uid = _derived_uid(
            "conformal_ivim_pmap_series", ref_volume.series_instance_uid, map_name
        )
        safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in map_name)

        for z in range(nz):
            sop_uid = _derived_uid(
                "conformal_ivim_pmap_sop", series_uid, map_name, z
            )
            fname = out_root / f"{safe_name}_z{z:03d}.dcm"

            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = SECONDARY_CAPTURE_SOP_CLASS_UID
            file_meta.MediaStorageSOPInstanceUID = sop_uid
            file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = _derived_uid("conformal_ivim_impl", "pmap")

            ds = FileDataset(str(fname), {}, file_meta=file_meta, preamble=b"\x00" * 128)

            _copy_phi_free_patient_attrs(ds, ref_volume)
            ds.StudyInstanceUID = ref_volume.study_instance_uid
            ds.SeriesInstanceUID = series_uid
            ds.FrameOfReferenceUID = ref_volume.frame_of_reference_uid
            ds.SOPClassUID = SECONDARY_CAPTURE_SOP_CLASS_UID
            ds.SOPInstanceUID = sop_uid

            ds.Modality = "MR"
            ds.ConversionType = "SYN"
            ds.SeriesNumber = 500 + series_idx
            ds.InstanceNumber = z + 1
            ds.SeriesDescription = f"conformalIVIM {map_name}"
            ds.ImageType = ["DERIVED", "SECONDARY", "PARAMETRIC_MAP", safe_name.upper()]

            ds.Rows = nx
            ds.Columns = ny
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = 16
            ds.BitsStored = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 0

            ds.PixelSpacing = [float(ref_volume.pixel_spacing[0]), float(ref_volume.pixel_spacing[1])]
            ds.SliceThickness = float(ref_volume.slice_thickness)
            ds.ImageOrientationPatient = [float(v) for v in ref_volume.image_orientation_patient]
            ipp = (
                list(ref_volume.slice_positions[z])
                if z < len(ref_volume.slice_positions)
                else (ref_volume.affine @ np.array([0.0, 0.0, float(z), 1.0]))[:3].tolist()
            )
            ds.ImagePositionPatient = [float(v) for v in ipp]
            ds.SliceLocation = float(ipp[2])

            ds.RescaleSlope = float(rescale_slope)
            ds.RescaleIntercept = float(rescale_intercept)
            ds.RescaleType = "US"

            slice_u16 = np.clip(
                np.round((clean[:, :, z] - rescale_intercept) / rescale_slope),
                0,
                65535,
            ).astype(np.uint16)
            ds.PixelData = slice_u16.tobytes()

            ds.save_as(str(fname), enforce_file_format=True)
            written.append(fname)

    return written


def _extract_2d_boundary_polygons(mask_2d: np.ndarray) -> list[list[tuple[float, float]]]:
    """Trace closed 2D pixel-boundary polygons for all foreground regions in ``mask_2d``.

    Returns a list of closed polygons, where each polygon is a list of
    ``(row_coord, col_coord)`` float vertices in voxel index coordinates.
    """
    m = np.asarray(mask_2d, dtype=bool)
    if not np.any(m):
        return []

    nx, ny = m.shape
    # Use doubled integer grid (2*r, 2*c) so half-pixel offsets (-0.5/+0.5) are exact integers.
    adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    rows, cols = np.nonzero(m)
    for r_i, c_i in zip(rows.tolist(), cols.tolist()):
        r0, r1 = 2 * r_i - 1, 2 * r_i + 1
        c0, c1 = 2 * c_i - 1, 2 * c_i + 1
        # Top border
        if r_i == 0 or not m[r_i - 1, c_i]:
            adj[(r0, c1)].append((r0, c0))
        # Left border
        if c_i == 0 or not m[r_i, c_i - 1]:
            adj[(r0, c0)].append((r1, c0))
        # Bottom border
        if r_i == nx - 1 or not m[r_i + 1, c_i]:
            adj[(r1, c0)].append((r1, c1))
        # Right border
        if c_i == ny - 1 or not m[r_i, c_i + 1]:
            adj[(r1, c1)].append((r0, c1))

    polygons: list[list[tuple[float, float]]] = []
    # Walk all directed edges into closed loops
    while adj:
        start = next(iter(adj))
        loop: list[tuple[int, int]] = [start]
        curr = start
        prev_dir: tuple[int, int] | None = None

        while True:
            outs = adj.get(curr)
            if not outs:
                break
            if len(outs) == 1 or prev_dir is None:
                nxt = outs.pop(0)
            else:
                # Prefer turning right to avoid crossing at checkerboard vertices
                pr, pc = prev_dir
                right_dir = (pc, -pr)
                pick_idx = 0
                for idx, cand in enumerate(outs):
                    dr = cand[0] - curr[0]
                    dc = cand[1] - curr[1]
                    if (dr, dc) == right_dir:
                        pick_idx = idx
                        break
                nxt = outs.pop(pick_idx)
            if not outs:
                del adj[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            curr = nxt
            if curr == start:
                break
            loop.append(curr)

        if len(loop) >= 3:
            # Simplify collinear intermediate vertices while keeping >= 3 points
            simplified: list[tuple[int, int]] = []
            n_pts = len(loop)
            for idx in range(n_pts):
                p_prev = loop[(idx - 1) % n_pts]
                p_curr = loop[idx]
                p_next = loop[(idx + 1) % n_pts]
                d1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
                d2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
                if d1[0] * d2[1] - d1[1] * d2[0] != 0:
                    simplified.append(p_curr)
            pts = simplified if len(simplified) >= 3 else loop
            polygons.append([(pt[0] / 2.0, pt[1] / 2.0) for pt in pts])

    return polygons


def write_rtstruct_contours(
    output_dir: Path | str,
    masks_dict: Mapping[str, np.ndarray],
    ref_volume: MultiBDICOMVolume,
    *,
    roi_colors: Mapping[str, Sequence[int]] | None = None,
    filename: str = "rtstruct_conformal_ivim.dcm",
) -> Path:
    """Serialize 3D boolean masks into a standards-compliant DICOM ``RTSTRUCT`` file.

    Maps closed 2D planar polygon contours to physical millimeter coordinates
    ``(x, y, z)`` via ``ref_volume.affine``, assigns distinct RGB display colors
    (default ``[255, 69, 0]`` for ``OOD_Voxel_Alert`` and ``[212, 175, 55]`` for
    ``High_Uncertainty_D_CI``), and populates ``ReferencedFrameOfReferenceSequence``,
    ``StructureSetROISequence``, ``ROIContourSequence``, and
    ``RTROIObservationsSequence``.
    """
    _require_pydicom()
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset  # type: ignore[import-not-found]
    from pydicom.sequence import Sequence as DicomSequence  # type: ignore[import-not-found]
    from pydicom.uid import ExplicitVRLittleEndian  # type: ignore[import-not-found]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / filename

    expected_shape = ref_volume.signals.shape[:3]
    _, _, nz = expected_shape

    series_uid = _derived_uid("conformal_ivim_rtstruct_series", ref_volume.series_instance_uid)
    sop_uid = _derived_uid("conformal_ivim_rtstruct_sop", series_uid)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = RTSTRUCT_SOP_CLASS_UID
    file_meta.MediaStorageSOPInstanceUID = sop_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = _derived_uid("conformal_ivim_impl", "rtstruct")

    ds = FileDataset(str(out_file), {}, file_meta=file_meta, preamble=b"\x00" * 128)

    _copy_phi_free_patient_attrs(ds, ref_volume)
    ds.StudyInstanceUID = ref_volume.study_instance_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = ref_volume.frame_of_reference_uid
    ds.SOPClassUID = RTSTRUCT_SOP_CLASS_UID
    ds.SOPInstanceUID = sop_uid

    ds.Modality = "RTSTRUCT"
    ds.SeriesNumber = 600
    ds.InstanceNumber = 1
    ds.SeriesDescription = "conformalIVIM Uncertainty & OOD RTSTRUCT"
    ds.StructureSetLabel = "CONFORMAL_IVIM"
    ds.StructureSetName = "conformalIVIM OOD & Uncertainty Contours"
    ds.StructureSetDate = ds.StudyDate
    ds.StructureSetTime = ds.StudyTime
    ds.Manufacturer = "conformalIVIM"

    # ReferencedFrameOfReferenceSequence -> RTReferencedStudySequence -> RTReferencedSeriesSequence
    contour_img_refs = []
    for z in range(nz):
        c_img = Dataset()
        c_img.ReferencedSOPClassUID = ref_volume.slice_sop_class_uid or MR_IMAGE_STORAGE_UID
        c_img.ReferencedSOPInstanceUID = (
            ref_volume.slice_sop_instance_uids[z]
            if z < len(ref_volume.slice_sop_instance_uids) and ref_volume.slice_sop_instance_uids[z]
            else _derived_uid("conformal_ivim_ref_slice", ref_volume.series_instance_uid, z)
        )
        contour_img_refs.append(c_img)

    rt_ref_series = Dataset()
    rt_ref_series.SeriesInstanceUID = ref_volume.series_instance_uid
    rt_ref_series.ContourImageSequence = DicomSequence(contour_img_refs)

    rt_ref_study = Dataset()
    rt_ref_study.ReferencedSOPClassUID = "1.2.840.10008.3.1.2.3.1"
    rt_ref_study.ReferencedSOPInstanceUID = ref_volume.study_instance_uid
    rt_ref_study.RTReferencedSeriesSequence = DicomSequence([rt_ref_series])

    ref_for = Dataset()
    ref_for.FrameOfReferenceUID = ref_volume.frame_of_reference_uid
    ref_for.RTReferencedStudySequence = DicomSequence([rt_ref_study])
    ds.ReferencedFrameOfReferenceSequence = DicomSequence([ref_for])

    colors_map: dict[str, list[int]] = dict(DEFAULT_ROI_COLORS)
    if roi_colors is not None:
        for k, v in roi_colors.items():
            colors_map[str(k)] = [int(c) for c in v]

    structure_set_rois: list[Dataset] = []
    roi_contours: list[Dataset] = []
    rt_roi_observations: list[Dataset] = []

    affine = np.asarray(ref_volume.affine, dtype=np.float64)

    for roi_num, (roi_name, mask_arr) in enumerate(masks_dict.items(), start=1):
        mask_3d = np.asarray(mask_arr, dtype=bool)
        if mask_3d.shape != expected_shape:
            raise ValueError(
                f"Mask {roi_name!r} shape {mask_3d.shape} != reference spatial shape {expected_shape}."
            )

        # 1. StructureSetROISequence item
        ss_roi = Dataset()
        ss_roi.ROINumber = roi_num
        ss_roi.ReferencedFrameOfReferenceUID = ref_volume.frame_of_reference_uid
        ss_roi.ROIName = str(roi_name)
        ss_roi.ROIGenerationAlgorithm = "AUTOMATIC"
        structure_set_rois.append(ss_roi)

        # 2. ROIContourSequence item
        roi_c = Dataset()
        roi_c.ReferencedROINumber = roi_num
        rgb = colors_map.get(
            str(roi_name),
            _FALLBACK_COLORS[(roi_num - 1) % len(_FALLBACK_COLORS)],
        )
        roi_c.ROIDisplayColor = [int(rgb[0]), int(rgb[1]), int(rgb[2])]

        slice_contours: list[Dataset] = []
        for z in range(nz):
            polys = _extract_2d_boundary_polygons(mask_3d[:, :, z])
            if not polys:
                continue
            ref_slice_sop = (
                ref_volume.slice_sop_instance_uids[z]
                if z < len(ref_volume.slice_sop_instance_uids) and ref_volume.slice_sop_instance_uids[z]
                else _derived_uid("conformal_ivim_ref_slice", ref_volume.series_instance_uid, z)
            )
            for poly in polys:
                coords_flat: list[float] = []
                for r_pt, c_pt in poly:
                    phys = affine @ np.array([r_pt, c_pt, float(z), 1.0], dtype=np.float64)
                    coords_flat.extend(
                        [
                            round(float(phys[0]), 4),
                            round(float(phys[1]), 4),
                            round(float(phys[2]), 4),
                        ]
                    )
                contour = Dataset()
                contour.ContourGeometricType = "CLOSED_PLANAR"
                contour.NumberOfContourPoints = len(poly)
                contour.ContourData = coords_flat

                c_img = Dataset()
                c_img.ReferencedSOPClassUID = ref_volume.slice_sop_class_uid or MR_IMAGE_STORAGE_UID
                c_img.ReferencedSOPInstanceUID = ref_slice_sop
                contour.ContourImageSequence = DicomSequence([c_img])
                slice_contours.append(contour)

        roi_c.ContourSequence = DicomSequence(slice_contours)
        roi_contours.append(roi_c)

        # 3. RTROIObservationsSequence item
        obs = Dataset()
        obs.ObservationNumber = roi_num
        obs.ReferencedROINumber = roi_num
        obs.ROIObservationLabel = str(roi_name)[:16]
        obs.RTROIInterpretedType = "ORGAN"
        obs.ROIInterpreter = ""
        rt_roi_observations.append(obs)

    ds.StructureSetROISequence = DicomSequence(structure_set_rois)
    ds.ROIContourSequence = DicomSequence(roi_contours)
    ds.RTROIObservationsSequence = DicomSequence(rt_roi_observations)

    ds.save_as(str(out_file), enforce_file_format=True)
    return out_file


__all__ = [
    "DEFAULT_ROI_COLORS",
    "RTSTRUCT_SOP_CLASS_UID",
    "SECONDARY_CAPTURE_SOP_CLASS_UID",
    "write_dicom_parametric_maps",
    "write_rtstruct_contours",
]
