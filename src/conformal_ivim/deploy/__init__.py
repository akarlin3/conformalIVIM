"""Clinical MLOps deployment add-on for ``conformal-ivim`` (MONAI Deploy MAP + DICOMweb).

All clinical DICOM / MONAI Deploy / DICOMweb dependencies are strictly isolated
under the optional ``conformal-ivim[deploy]`` extra and imported lazily so the
core ``conformal-ivim`` installation remains NumPy/SciPy-light and PHI-free.
"""
from __future__ import annotations

DEPLOY_INSTALL_HINT = (
    "Install conformal-ivim[deploy] for MONAI Deploy / DICOMweb support"
)


def _require_optional(module_name: str):
    """Import an optional clinical deployment dependency with a helpful error message."""
    import importlib

    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(DEPLOY_INSTALL_HINT) from exc


from conformal_ivim.deploy.dicom_dwi import (  # noqa: E402
    MultiBDICOMVolume,
    generate_synthetic_multib_dicom_series,
    load_multib_dicom_series,
)
from conformal_ivim.deploy.dicom_writers import (  # noqa: E402
    write_dicom_parametric_maps,
    write_rtstruct_contours,
)
from conformal_ivim.deploy.monai_app import (  # noqa: E402
    ClinicalDICOMExportOperator,
    ConformalIVIMDeployApp,
    ConformalIVIMInferenceOperator,
    MultiBDICOMLoaderOperator,
)
from conformal_ivim.deploy.pacs_router import (  # noqa: E402
    OrthancDICOMwebClient,
    run_pacs_roundtrip,
)

__all__ = [
    "DEPLOY_INSTALL_HINT",
    "MultiBDICOMVolume",
    "load_multib_dicom_series",
    "generate_synthetic_multib_dicom_series",
    "write_dicom_parametric_maps",
    "write_rtstruct_contours",
    "MultiBDICOMLoaderOperator",
    "ConformalIVIMInferenceOperator",
    "ClinicalDICOMExportOperator",
    "ConformalIVIMDeployApp",
    "OrthancDICOMwebClient",
    "run_pacs_roundtrip",
]
