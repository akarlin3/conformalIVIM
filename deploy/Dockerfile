# syntax=docker/dockerfile:1
# Multi-stage MONAI Application Package (MAP) for conformalIVIM v1.4.0

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[deploy]"

# -----------------------------------------------------------------------------
# Final minimal runtime stage
# -----------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="conformalIVIM MONAI Deploy MAP" \
      org.opencontainers.image.version="1.4.0" \
      org.opencontainers.image.description="PACS-to-RTSTRUCT Conformal IVIM Inference, Voxel OOD & Shift Gating MAP" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    MONAI_INPUTPATH="/var/monai/input" \
    MONAI_OUTPUTPATH="/var/monai/output" \
    ORTHANC_DICOMWEB_URL="http://orthanc:8042/dicom-web"

COPY --from=builder /opt/venv /opt/venv

RUN mkdir -p /var/monai/input /var/monai/output

VOLUME ["/var/monai/input", "/var/monai/output"]

ENTRYPOINT ["python", "-m", "conformal_ivim.deploy.monai_app"]
CMD ["-i", "/var/monai/input", "-o", "/var/monai/output"]
