"""Tests for the v1.4.0 PACS-to-RTSTRUCT MONAI Deploy pipeline and DICOM I/O."""
from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pytest

from conformal_ivim.cli import main as cli_main
from conformal_ivim.deploy import (
    DEPLOY_INSTALL_HINT,
    ConformalIVIMDeployApp,
    OrthancDICOMwebClient,
    generate_synthetic_multib_dicom_series,
    load_multib_dicom_series,
)
from conformal_ivim.deploy.dicom_dwi import extract_diffusion_bvalue
from conformal_ivim.deploy.dicom_writers import RTSTRUCT_SOP_CLASS_UID


def test_lazy_import_guard_raises_helpful_error(monkeypatch, tmp_path: Path) -> None:
    real_import = builtins.__import__

    def _block_pydicom(name, *args, **kwargs):
        if name == "pydicom" or name.startswith("pydicom."):
            raise ImportError("simulated missing pydicom")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pydicom)
    with pytest.raises(ImportError, match="conformal-ivim\\[deploy\\]"):
        generate_synthetic_multib_dicom_series(tmp_path / "blocked")
    with pytest.raises(ImportError, match="conformal-ivim\\[deploy\\]"):
        load_multib_dicom_series(tmp_path / "blocked")
    assert "conformal-ivim[deploy]" in DEPLOY_INSTALL_HINT


def test_synthetic_multib_dicom_roundtrip_and_vendor_tags(tmp_path: Path) -> None:
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset

    shape = (16, 16, 4)
    bvalues = (800, 0, 100, 50, 20, 400, 200)  # intentionally unsorted input
    dwi_dir = generate_synthetic_multib_dicom_series(
        tmp_path / "synth_dwi",
        shape=shape,
        bvalues=bvalues,
        snr=30.0,
        seed=42,
    )
    dcm_files = list(dwi_dir.glob("*.dcm"))
    assert len(dcm_files) == shape[2] * len(bvalues)

    vol = load_multib_dicom_series(dwi_dir)
    assert vol.signals.shape == (*shape, len(bvalues))
    assert np.allclose(vol.bvalues, sorted(bvalues))
    assert vol.affine.shape == (4, 4)
    assert np.allclose(vol.affine[3, :], [0.0, 0.0, 0.0, 1.0])
    # Verify slice step in affine matches slice thickness (4.0 mm along Z)
    assert np.allclose(vol.affine[:3, 2], [0.0, 0.0, 4.0])
    assert vol.study_instance_uid.startswith("2.25.")
    assert vol.series_instance_uid.startswith("2.25.")
    assert vol.frame_of_reference_uid.startswith("2.25.")
    assert len(vol.slice_sop_instance_uids) == shape[2]

    # Verify vendor-tag fallbacks (Siemens, GE, Philips)
    ds_siemens = Dataset()
    ds_siemens.add_new((0x0019, 0x100C), "IS", "400")
    assert extract_diffusion_bvalue(ds_siemens) == pytest.approx(400.0)

    ds_ge = Dataset()
    ds_ge.add_new((0x0043, 0x1039), "IS", ["1000000800", "0", "0", "0"])
    assert extract_diffusion_bvalue(ds_ge) == pytest.approx(800.0)

    ds_philips = Dataset()
    ds_philips.add_new((0x2001, 0x1003), "FL", 200.0)
    assert extract_diffusion_bvalue(ds_philips) == pytest.approx(200.0)

    # Confirm PHI-free synthetic metadata on disk
    sample_ds = pydicom.dcmread(str(dcm_files[0]))
    assert str(sample_ds.PatientName) == "SYNTHETIC^PHANTOM"


def test_conformal_ivim_deploy_app_end_to_end(tmp_path: Path) -> None:
    pydicom = pytest.importorskip("pydicom")

    in_dir = generate_synthetic_multib_dicom_series(
        tmp_path / "input_dwi",
        shape=(16, 16, 4),
        bvalues=(0, 20, 50, 100, 200, 400, 800),
        snr=30.0,
        seed=42,
    )
    vol = load_multib_dicom_series(in_dir)
    out_dir = tmp_path / "output_map"

    app = ConformalIVIMDeployApp(alpha=0.10, ood_alpha=0.05, seed=42, n_train=140, n_cal=120)
    res = app.run_local(in_dir, out_dir)

    # 1. Parametric Map DICOM checks (4 maps x 4 slices = 16 files)
    pmap_paths = res["parametric_map_paths"]
    assert len(pmap_paths) == 4 * 4
    seen_descriptions = set()
    for p in pmap_paths:
        assert p.is_file()
        ds = pydicom.dcmread(str(p))
        assert str(ds.StudyInstanceUID) == vol.study_instance_uid
        assert str(ds.FrameOfReferenceUID) == vol.frame_of_reference_uid
        assert len(ds.ImagePositionPatient) == 3
        assert len(ds.ImageOrientationPatient) == 6
        assert len(ds.PixelSpacing) == 2
        seen_descriptions.add(str(ds.SeriesDescription))
    for expected_map in ("D_map", "Dstar_map", "f_map", "D_ci_width"):
        assert f"conformalIVIM {expected_map}" in seen_descriptions

    # 2. RTSTRUCT DICOM checks
    rt_path = res["rtstruct_path"]
    assert rt_path.is_file()
    rt_ds = pydicom.dcmread(str(rt_path))
    assert str(rt_ds.Modality) == "RTSTRUCT"
    assert str(rt_ds.SOPClassUID) == RTSTRUCT_SOP_CLASS_UID
    assert str(rt_ds.StudyInstanceUID) == vol.study_instance_uid
    assert str(rt_ds.FrameOfReferenceUID) == vol.frame_of_reference_uid
    assert len(rt_ds.ReferencedFrameOfReferenceSequence) == 1
    assert len(rt_ds.StructureSetROISequence) == 2

    roi_names = [str(r.ROIName) for r in rt_ds.StructureSetROISequence]
    assert roi_names == ["OOD_Voxel_Alert", "High_Uncertainty_D_CI"]

    assert len(rt_ds.ROIContourSequence) == 2
    ood_roi = rt_ds.ROIContourSequence[0]
    unc_roi = rt_ds.ROIContourSequence[1]
    assert [int(c) for c in ood_roi.ROIDisplayColor] == [255, 69, 0]
    assert [int(c) for c in unc_roi.ROIDisplayColor] == [212, 175, 55]
    # Planted OOD patch + high-uncertainty voxels must yield non-empty closed planar contours
    assert len(ood_roi.ContourSequence) > 0
    assert len(unc_roi.ContourSequence) > 0
    first_contour = ood_roi.ContourSequence[0]
    assert str(first_contour.ContourGeometricType) == "CLOSED_PLANAR"
    assert int(first_contour.NumberOfContourPoints) >= 4
    assert len(first_contour.ContourData) == 3 * int(first_contour.NumberOfContourPoints)

    # 3. Timestamped audit_log_*.json checks
    audit_path = res["audit_log_path"]
    assert audit_path.is_file()
    assert audit_path.name.startswith("audit_log_") and audit_path.name.endswith(".json")
    audit_json = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit_json["StudyInstanceUID"] == vol.study_instance_uid
    assert audit_json["inference_seconds"] > 0.0
    assert 0.0 < audit_json["ood_fraction"] < 1.0
    att = audit_json["attestation"]
    assert len(att["input_sha256"]) == 64
    assert len(att["report_sha256"]) == 64
    assert audit_json["audit_report"]["package"] == "conformal-ivim"


def test_cli_deploy_demo_and_pacs_client_init(tmp_path: Path, capsys) -> None:
    pytest.importorskip("pydicom")
    out_dir = tmp_path / "cli_demo_out"
    rc = cli_main(["deploy-demo", "--out", str(out_dir), "--shape", "16,16,4", "--seed", "42", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["rtstruct_path"]).is_file()
    assert Path(payload["audit_log_path"]).is_file()
    assert len(payload["input_sha256"]) == 64
    assert len(payload["report_sha256"]) == 64

    client = OrthancDICOMwebClient("http://localhost:8042/dicom-web")
    assert client.orthanc_url == "http://localhost:8042/dicom-web"
