# Build from the rsinner repository root. No network or device access needed.
ARG BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler
FROM ${BASE_IMAGE}
COPY integrations/vllm-ascend/platform.patch /opt/rsinner-src/platform.patch
COPY pyproject.toml /opt/rsinner-src/
COPY rsinner/*.py /opt/rsinner-src/rsinner/
RUN cd /vllm-workspace/vllm-ascend && \
    git apply --check /opt/rsinner-src/platform.patch && \
    git apply /opt/rsinner-src/platform.patch && \
    python -m pip install --no-index --no-build-isolation --no-deps --force-reinstall /opt/rsinner-src && \
    python -m py_compile vllm_ascend/platform.py vllm_ascend/ascend_config.py && \
    python -c "from rsinner.ascend import configure"
COPY examples/ascend_switch_cpu.py examples/replica_probe.py examples/ascend_session_probe.py /opt/rsinner-src/examples/
