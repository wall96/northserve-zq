ARG BASE_IMAGE=harbor.local.clusters/bp/lmsysorg/sglang:dev-cu13-0909-demotion-ssd-video-autotune
FROM ${BASE_IMAGE}

# This is the Infrawaves source revision used to validate the patch. Override
# at build time if the image is built from a later compatible branch revision.
ARG SGLANG_REF=c60dd2696b771b937524a7df8316bf312deddf0a
ARG SGLANG_REPO=https://github.com/Infrawaves/sglang.git

USER root
WORKDIR /opt

# Keep the CUDA/FlashInfer/DeepGEMM stack from the base image. Only the Python
# source tree is overlaid, so no CUDA extension rebuild is required by this
# metrics-only patch.
RUN if ! command -v git >/dev/null 2>&1; then \
      apt-get update && apt-get install -y --no-install-recommends git ca-certificates && \
      rm -rf /var/lib/apt/lists/*; \
    fi && \
    git clone --depth 1 "${SGLANG_REPO}" /opt/sglang-src && \
    cd /opt/sglang-src && \
    git fetch --depth 1 origin "${SGLANG_REF}" && \
    git checkout --detach "${SGLANG_REF}"

COPY eplb-kimi-k3-metrics.patch /tmp/eplb-kimi-k3-metrics.patch

RUN cd /opt/sglang-src && \
    git apply --check /tmp/eplb-kimi-k3-metrics.patch && \
    git apply /tmp/eplb-kimi-k3-metrics.patch && \
    python -m compileall -q \
      python/sglang/srt/layers/moe/topk.py \
      python/sglang/srt/models/kimi_k3.py

# Put the patched source ahead of the wheel that is already present in the
# base image. This avoids rebuilding the image's compiled CUDA extensions.
ENV PYTHONPATH=/opt/sglang-src/python

# The base image entrypoint/CMD is intentionally preserved.
