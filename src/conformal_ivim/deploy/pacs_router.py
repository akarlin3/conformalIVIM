"""Orthanc DICOMweb bridge (WADO-RS / STOW-RS) for ``conformal-ivim`` clinical MAP."""
from __future__ import annotations

import base64
import email
import json
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from conformal_ivim.deploy.monai_app import ConformalIVIMDeployApp

_DEPLOY_IMPORT_ERR = (
    "Install conformal-ivim[deploy] for MONAI Deploy / DICOMweb support"
)


def _require_pydicom():
    try:
        import pydicom  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(_DEPLOY_IMPORT_ERR) from exc
    return pydicom


def _try_dicomweb_client():
    try:
        from dicomweb_client.api import DICOMwebClient  # type: ignore[import-not-found]

        return DICOMwebClient
    except ImportError:
        return None


class OrthancDICOMwebClient:
    """DICOMweb (WADO-RS / STOW-RS) client targeting an Orthanc ``/dicom-web`` endpoint.

    Uses ``dicomweb-client`` when installed and transparently falls back to a
    standards-compliant ``urllib`` multipart/related client so zero extra
    runtime dependencies are required beyond ``pydicom``.
    """

    def __init__(
        self,
        orthanc_url: str = "http://localhost:8042/dicom-web",
        *,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.orthanc_url = orthanc_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout = float(timeout)

        client_cls = _try_dicomweb_client()
        if client_cls is not None:
            kwargs: dict[str, Any] = {"url": self.orthanc_url}
            if username is not None and password is not None:
                kwargs["username"] = username
                kwargs["password"] = password
            self._client = client_cls(**kwargs)
        else:
            self._client = None

    def _auth_headers(self) -> dict[str, str]:
        if self.username is not None and self.password is not None:
            token = base64.b64encode(f"{self.username}:{self.password}".encode("utf-8")).decode(
                "ascii"
            )
            return {"Authorization": f"Basic {token}"}
        return {}

    def push_dicom_directory(self, dicom_dir: Path | str) -> dict[str, Any]:
        """Upload all ``.dcm`` files in ``dicom_dir`` to Orthanc via STOW-RS."""
        pydicom = _require_pydicom()
        root = Path(dicom_dir)
        dcm_files = sorted(p for p in root.rglob("*.dcm") if p.is_file())
        if not dcm_files:
            raise ValueError(f"No .dcm files found to push in {root}")

        if self._client is not None:
            datasets = [pydicom.dcmread(str(p)) for p in dcm_files]
            resp = self._client.store_instances(datasets=datasets)
            return {"uploaded_count": len(dcm_files), "backend": "dicomweb-client", "response": str(resp)}

        # Pure stdlib STOW-RS multipart/related; type="application/dicom" upload
        boundary = f"conformalivim_{uuid.uuid4().hex}"
        chunks: list[bytes] = []
        for path in dcm_files:
            raw = path.read_bytes()
            chunks.append(
                f"--{boundary}\r\nContent-Type: application/dicom\r\n\r\n".encode("ascii")
                + raw
                + b"\r\n"
            )
        chunks.append(f"--{boundary}--\r\n".encode("ascii"))
        body = b"".join(chunks)

        headers = {
            "Content-Type": f'multipart/related; type="application/dicom"; boundary={boundary}',
            "Accept": "application/dicom+json",
            **self._auth_headers(),
        }
        req = urllib.request.Request(
            f"{self.orthanc_url}/studies",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            status = int(getattr(resp, "status", 200))
            payload = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(payload) if payload else {}
            except json.JSONDecodeError:
                parsed = {"raw": payload}
        return {
            "uploaded_count": len(dcm_files),
            "backend": "urllib",
            "status": status,
            "response": parsed,
        }

    def pull_study_series(
        self,
        study_uid: str,
        series_uid: str,
        dest_dir: Path | str,
    ) -> list[Path]:
        """Download all DICOM instances of a study/series from Orthanc via WADO-RS."""
        _require_pydicom()
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []

        if self._client is not None:
            instances = self._client.retrieve_series(
                study_instance_uid=study_uid,
                series_instance_uid=series_uid,
            )
            for idx, ds in enumerate(instances):
                sop = str(getattr(ds, "SOPInstanceUID", f"instance_{idx:04d}"))
                out_file = dest / f"{sop}.dcm"
                ds.save_as(str(out_file), enforce_file_format=True)
                saved.append(out_file)
            return saved

        url = f"{self.orthanc_url}/studies/{study_uid}/series/{series_uid}"
        headers = {
            "Accept": 'multipart/related; type="application/dicom"',
            **self._auth_headers(),
        }
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()

        # Parse multipart/related DICOM payload
        msg = email.message_from_bytes(
            f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + raw
        )
        idx = 0
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_maintype() == "multipart":
                    continue
                payload_bytes = part.get_payload(decode=True)
                if not payload_bytes:
                    continue
                out_file = dest / f"wado_{idx:04d}.dcm"
                out_file.write_bytes(payload_bytes)
                saved.append(out_file)
                idx += 1
        elif raw:
            out_file = dest / "wado_0000.dcm"
            out_file.write_bytes(raw)
            saved.append(out_file)

        if not saved:
            raise RuntimeError(
                f"WADO-RS returned zero DICOM instances for study={study_uid}, series={series_uid}."
            )
        return saved

    def run_pacs_roundtrip(
        self,
        study_uid: str,
        series_uid: str,
        work_dir: Path | str,
        *,
        alpha: float = 0.10,
        ood_alpha: float = 0.05,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Pull multi-b DWI -> run ``ConformalIVIMDeployApp`` -> push Parametric Maps + RTSTRUCT."""
        root = Path(work_dir)
        in_dir = root / "input_dwi"
        out_dir = root / "output_map"
        pulled = self.pull_study_series(study_uid, series_uid, in_dir)

        app = ConformalIVIMDeployApp(alpha=alpha, ood_alpha=ood_alpha, seed=seed)
        result = app.run_local(in_dir, out_dir)

        push_resp = self.push_dicom_directory(out_dir)
        return {
            "orthanc_url": self.orthanc_url,
            "study_uid": study_uid,
            "series_uid": series_uid,
            "pulled_count": len(pulled),
            "pushed": push_resp,
            **result,
        }


def run_pacs_roundtrip(
    orthanc_url: str,
    study_uid: str,
    series_uid: str,
    work_dir: Path | str,
    *,
    username: str | None = None,
    password: str | None = None,
    alpha: float = 0.10,
    ood_alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Pull multi-b DWI from Orthanc, execute ``ConformalIVIMDeployApp``, and push outputs back."""
    client = OrthancDICOMwebClient(
        orthanc_url=orthanc_url,
        username=username,
        password=password,
    )
    return client.run_pacs_roundtrip(
        study_uid=study_uid,
        series_uid=series_uid,
        work_dir=work_dir,
        alpha=alpha,
        ood_alpha=ood_alpha,
        seed=seed,
    )


__all__ = ["OrthancDICOMwebClient", "run_pacs_roundtrip"]
