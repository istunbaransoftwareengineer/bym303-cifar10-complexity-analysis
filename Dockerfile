# Reproducible environment for the whole study: PyTorch 2.6 + CUDA 12.4 + all measurement tools.
# Runs on CPU-only machines too (tests, analysis, CPU benchmark); GPU experiments need
# the NVIDIA Container Toolkit:  docker run --gpus all ...
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /workspace

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt pytest ruff

COPY . .

# default: one-minute smoke test of the main protocol
CMD ["python", "src/run_experiments.py", "--config", "configs/quick.yaml"]
