# syntax=docker/dockerfile:1
# Regenerates the submitted First Letters image of PHerc0358 (mesh PHerc0358_siteB_X5) and its controls from public
# inputs, then compares them pixel by pixel with the submitted PNG files.  See README.md in this folder.
#
# Build (from the root of the repository):
#   docker build -f reproduce/Dockerfile -t pherc0358-reproduce .
# Run (NVIDIA GPU, NVIDIA Container Toolkit; outputs and caches go to the mounted folder):
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/repro_out:/work" pherc0358-reproduce        # version 2 (X5)
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/repro_out:/work" pherc0358-reproduce W2     # version 1, approximate
# Result: repro_out/X5/compare_report.md (expected: every image byte-identical to the submitted one).
#
# System requirements: Linux x86-64 host with one NVIDIA GPU (2.6 GB of GPU memory used) and a driver that supports CUDA 13.0
# (R580 or later); 8 GB of RAM; 4 GB of free disk in the mounted folder (2.9 GB of CT chunks, 0.5 GB stack, 0.2 GB chart,
# 0.14 GB weights, maps and images); network access to the public S3 bucket and to Hugging Face at run time.
# Image size about 6 GB.  Run time on one RTX A6000: about 6½ minutes, of which 1 minute of CT download.

# Public CUDA base image (CUDA 13.0.3, Ubuntu 24.04), pinned by digest.  The CUDA libraries themselves come with the
# pinned torch wheels; the base image provides the CUDA-compatible userland for the NVIDIA Container Toolkit.
FROM nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1

ENV DEBIAN_FRONTEND=noninteractive
# libfribidi0: Pillow lays out the caption text with libraqm only when FriBiDi is present; without it the captions shift
# by about one pixel and the PNG is no longer byte-identical to the submitted one (the ink maps are identical either way).
# If the Ubuntu archive is unreachable (it was on 2026-12-01), the same packages are taken from a public Ubuntu mirror.
RUN pkgs="ca-certificates git libfribidi0"; \
    { apt-get update && apt-get install -y --no-install-recommends $pkgs; } \
 || { sed -i -e "s#http://archive.ubuntu.com#http://azure.archive.ubuntu.com#g" -e "s#http://security.ubuntu.com#http://azure.archive.ubuntu.com#g" \
        /etc/apt/sources.list.d/ubuntu.sources \
      && apt-get update && apt-get install -y --no-install-recommends $pkgs; } \
 && rm -rf /var/lib/apt/lists/*

# Python 3.14.7 and the pinned packages, installed with uv 0.12.10 (the versions that produced the submission).
COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv python install 3.14.7 && uv venv --python 3.14.7 /opt/venv
COPY reproduce/requirements.txt /opt/requirements.txt
RUN uv pip install --python /opt/venv/bin/python -r /opt/requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match

# Source of the public `vesuvius` package (ScrollPrize/villa) at the pinned commit; only vesuvius/src is used.
ARG VILLA_COMMIT=ccb431818fa68059138f2c964ae299fc474ff116
RUN git init -q /opt/villa \
 && git -C /opt/villa remote add origin https://github.com/ScrollPrize/villa.git \
 && git -C /opt/villa sparse-checkout set vesuvius/src \
 && git -C /opt/villa fetch -q --depth 1 --filter=blob:none origin "$VILLA_COMMIT" \
 && git -C /opt/villa checkout -q FETCH_HEAD \
 && test "$(git -C /opt/villa rev-parse HEAD)" = "$VILLA_COMMIT" \
 && rm -rf /opt/villa/.git

# The submitted files (mesh, images, controls) and the reproduction scripts, at the same relative places as in the repository.
COPY submissions/03_2026-11-11_X5 /opt/repo/submissions/03_2026-11-11_X5
COPY submissions/01_2026-11-10_W2 /opt/repo/submissions/01_2026-11-10_W2
COPY reproduce /opt/repo/reproduce
RUN chmod +x /opt/repo/reproduce/reproduce.sh \
 && cd /opt/repo/submissions/03_2026-11-11_X5 && sha256sum -c SHA256SUMS \
 && cd /opt/repo/submissions/01_2026-11-10_W2 && sha256sum -c SHA256SUMS

# HOME=/tmp so that a non-root user (docker run --user) has a writable home for library caches.
ENV PYTHON=/opt/venv/bin/python VILLA_SRC=/opt/villa/vesuvius/src WORK_DIR=/work HOME=/tmp
LABEL org.opencontainers.image.title="PHerc0358 First Letters submission: image reproduction" \
      org.opencontainers.image.description="Regenerates PHerc0358_siteB_X5.png and its controls from the public CT, the public Reader V3 weights and the submitted mesh" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /work
VOLUME ["/work"]
ENTRYPOINT ["/opt/repo/reproduce/reproduce.sh"]
CMD ["X5"]
