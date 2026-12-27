"""Volumetric 3D/4D NIfTI and NumPy DWI fitting with conformal prediction intervals."""
from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from conformal_ivim.conformal import ConformalIVIM
from conformal_ivim.estimators import NLLSEstimator, PARAM_NAMES
from conformal_ivim.forward import DEFAULT_B_VALUES, resolve_clinical_b, simulate_ivim_signal

_NIFTI_DTYPES: Dict[int, Any] = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def _load_bvals_input(bvals: Union[np.ndarray, Sequence[float], str, Path, None]) -> np.ndarray:
    if bvals is None:
        return DEFAULT_B_VALUES.copy()
    if isinstance(bvals, (str, Path)):
        p = Path(bvals)
        if p.is_file():
            tokens = p.read_text(encoding="utf-8").split()
            return np.asarray([float(tok) for tok in tokens], dtype=np.float64)
        return resolve_clinical_b(str(bvals))
    return np.asarray(bvals, dtype=np.float64)


def _read_nifti_minimal(path: Path) -> np.ndarray:
    try:
        import nibabel as nib  # type: ignore[import-not-found]

        return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float64)
    except ImportError:
        pass

    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    if len(raw) < 348:
        raise ValueError(f"Invalid NIfTI-1 file (too short): {path}")
    sizeof_hdr = struct.unpack("<i", raw[:4])[0]
    endian = "<" if sizeof_hdr == 348 else ">"
    dims = struct.unpack(endian + "8h", raw[40:56])
    ndim = max(1, min(int(dims[0]), 7))
    shape = tuple(int(dims[i + 1]) for i in range(ndim))
    datatype = int(struct.unpack(endian + "h", raw[70:72])[0])
    vox_offset = max(348, int(round(struct.unpack(endian + "f", raw[108:112])[0])))
    scl_slope, scl_inter = struct.unpack(endian + "2f", raw[112:120])
    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype code {datatype} in {path}")
    np_dt = np.dtype(_NIFTI_DTYPES[datatype]).newbyteorder(endian)
    n_elems = int(np.prod(shape))
    arr = np.frombuffer(raw, dtype=np_dt, count=n_elems, offset=vox_offset)
    data = np.asarray(arr.reshape(shape, order="F"), dtype=np.float64)
    if np.isfinite(scl_slope) and scl_slope != 0.0:
        data = data * float(scl_slope) + (float(scl_inter) if np.isfinite(scl_inter) else 0.0)
    return data


def _load_array_or_nifti(src: Union[np.ndarray, str, Path]) -> np.ndarray:
    if isinstance(src, (str, Path)):
        return _read_nifti_minimal(Path(src))
    if hasattr(src, "get_fdata"):
        return np.asarray(src.get_fdata(), dtype=np.float64)
    return np.asarray(src, dtype=np.float64)


def fit_predict_volume(
    dwi: Union[np.ndarray, str, Path],
    bvals: Union[np.ndarray, Sequence[float], str, Path, None] = None,
    mask: Union[np.ndarray, str, Path, None] = None,
    *,
    method: str = "cqr",
    alpha: float = 0.10,
    cal_signals: Optional[np.ndarray] = None,
    cal_params: Optional[np.ndarray] = None,
    train_signals: Optional[np.ndarray] = None,
    train_params: Optional[np.ndarray] = None,
    snr: float = 30.0,
    n_train: int = 300,
    n_cal: int = 250,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit IVIM parameter maps and conformal prediction intervals across a 3D or 4D DWI volume.

    Parameters
    ----------
    dwi : np.ndarray, str, or Path
        3D ``(H, W, N_b)`` or 4D ``(X, Y, Z, N_b)`` DWI array, or path to a
        ``.nii`` / ``.nii.gz`` volume.
    bvals : array-like, str, or Path, optional
        Diffusion-weighting ``b``-values (``s/mm^2``) or path to an FSL ``.bval`` file.
    mask : np.ndarray, str, or Path, optional
        Boolean/binary spatial ROI mask matching ``dwi.shape[:-1]``.
    method : {'split', 'cqr'}, default='cqr'
        Conformalization strategy passed to :class:`~conformal_ivim.ConformalIVIM`.
    alpha : float, default=0.10
        Target miscoverage rate in ``(0, 1)``.
    cal_signals, cal_params : np.ndarray, optional
        Optional labeled calibration curves ``(N_cal, N_b)`` and parameters ``(N_cal, 3)``.
        When omitted, deterministic synthetic calibration draws matching ``bvals`` are generated.
    train_signals, train_params : np.ndarray, optional
        Optional training data for ``method='cqr'``.
    snr : float, default=30.0
        Baseline SNR used when generating synthetic calibration data.
    n_train, n_cal : int
        Number of synthetic training/calibration voxels when external splits are omitted.
    seed : int, default=42
        Deterministic seed for synthetic calibration and quantile regression.

    Returns
    -------
    dict
        Dictionary containing ``D``, ``Dstar``, ``f`` point-estimate maps,
        ``lower`` / ``upper`` / ``width`` spatial maps ``(*spatial_shape, 3)``,
        ``mask``, ``n_voxels_fitted``, ``method``, ``alpha``, and ``bvals``.
    """
    vol = _load_array_or_nifti(dwi)
    if vol.ndim < 2:
        raise ValueError(f"`dwi` must have at least 2 dimensions (voxels..., b); got shape {vol.shape}.")
    b_arr = _load_bvals_input(bvals)
    if vol.shape[-1] != b_arr.size:
        raise ValueError(
            f"Last axis of `dwi` ({vol.shape[-1]}) must match len(bvals) ({b_arr.size})."
        )

    spatial_shape = vol.shape[:-1]
    if mask is None:
        mask_arr = np.ones(spatial_shape, dtype=bool)
    else:
        m_raw = _load_array_or_nifti(mask)
        mask_arr = np.isfinite(m_raw) & (m_raw > 0)
        if mask_arr.shape != spatial_shape:
            raise ValueError(f"`mask` shape {mask_arr.shape} must match spatial shape {spatial_shape}.")

    flat_sig = vol[mask_arr]
    n_vox = int(flat_sig.shape[0])
    if n_vox == 0:
        raise ValueError("ROI mask contains zero True voxels.")

    # Normalize each voxel/curve by b_min signal so calibration, training, & inference share unit S0 scale.
    b0_idx = int(np.argmin(b_arr))

    def _norm_b0(arr: np.ndarray) -> np.ndarray:
        if arr.ndim != 2 or arr.shape[1] != b_arr.size:
            raise ValueError(
                f"Signal array must have shape (N, {b_arr.size}); got {arr.shape}."
            )
        s0 = np.maximum(arr[:, b0_idx : b0_idx + 1], 1e-12)
        return arr / s0

    flat_norm = _norm_b0(flat_sig)

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    if cal_signals is None or cal_params is None:
        d_c = rng.uniform(0.5e-3, 3.0e-3, size=int(n_cal))
        ds_c = rng.uniform(10.0e-3, 100.0e-3, size=int(n_cal))
        f_c = rng.uniform(0.05, 0.40, size=int(n_cal))
        cal_params_arr = np.column_stack([d_c, ds_c, f_c])
        cal_sig_arr = simulate_ivim_signal(b_arr, D=d_c, Dstar=ds_c, f=f_c, snr=snr, noise="rician", rng=rng)
    else:
        cal_sig_arr = _norm_b0(np.asarray(cal_signals, dtype=np.float64))
        cal_params_arr = np.asarray(cal_params, dtype=np.float64)

    nlls = NLLSEstimator(b=b_arr)
    point_flat = nlls.predict(flat_norm)

    if method == "cqr":
        if train_signals is None or train_params is None:
            d_t = rng.uniform(0.5e-3, 3.0e-3, size=int(n_train))
            ds_t = rng.uniform(10.0e-3, 100.0e-3, size=int(n_train))
            f_t = rng.uniform(0.05, 0.40, size=int(n_train))
            train_params_arr = np.column_stack([d_t, ds_t, f_t])
            train_sig_arr = simulate_ivim_signal(
                b_arr, D=d_t, Dstar=ds_t, f=f_t, snr=snr, noise="rician", rng=rng
            )
        else:
            train_sig_arr = _norm_b0(np.asarray(train_signals, dtype=np.float64))
            train_params_arr = np.asarray(train_params, dtype=np.float64)
        cp = ConformalIVIM(method="cqr", alpha=alpha, b=b_arr, random_state=int(seed))
        cp.fit_calibrate(train_sig_arr, train_params_arr, cal_sig_arr, cal_params_arr)
    elif method == "split":
        cp = ConformalIVIM(estimator=nlls, method="split", alpha=alpha, b=b_arr, random_state=int(seed))
        cp.calibrate(cal_sig_arr, cal_params_arr)
    else:
        raise ValueError(f"Unsupported method {method!r}; expected 'split' or 'cqr'.")

    lo_flat, hi_flat = cp.predict_interval(flat_norm)

    point_map = np.full(spatial_shape + (3,), np.nan, dtype=np.float64)
    lower_map = np.full(spatial_shape + (3,), np.nan, dtype=np.float64)
    upper_map = np.full(spatial_shape + (3,), np.nan, dtype=np.float64)
    point_map[mask_arr] = point_flat
    lower_map[mask_arr] = lo_flat
    upper_map[mask_arr] = hi_flat

    return {
        "D": point_map[..., 0],
        "Dstar": point_map[..., 1],
        "f": point_map[..., 2],
        "point": point_map,
        "lower": lower_map,
        "upper": upper_map,
        "width": upper_map - lower_map,
        "param_names": PARAM_NAMES,
        "mask": mask_arr,
        "n_voxels_fitted": n_vox,
        "method": method,
        "alpha": float(alpha),
        "bvals": b_arr,
    }


__all__ = ["fit_predict_volume"]
