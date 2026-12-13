# Time, Memory, Energy and Accuracy of Deep Learning Models on CIFAR-10

[![tests](https://github.com/istunbaransoftwareengineer/bym303-cifar10-complexity-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/istunbaransoftwareengineer/bym303-cifar10-complexity-analysis/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Live results](https://img.shields.io/badge/live-interactive%20results-2a78d6)](https://istunbaransoftwareengineer.github.io/bym303-cifar10-complexity-analysis/)

**An empirical algorithm-analysis study:** five image classifiers are trained from scratch
on CIFAR-10 under one controlled protocol, and every run is measured in four dimensions —
**time, memory, energy and accuracy** — separately for training and inference. The
measurements are then confronted with the analytical complexity of each network.

🔎 **Interactive results:** [istunbaransoftwareengineer.github.io/bym303-cifar10-complexity-analysis](https://istunbaransoftwareengineer.github.io/bym303-cifar10-complexity-analysis/) — filter models, switch metrics, hover for exact values

📄 **Paper:** [`paper/BYM 303 Proje Raporu.pdf`](paper/BYM%20303%20Proje%20Raporu.pdf) (IEEE conference format, 10 pages) ·
🎞️ **Slides:** [`sunum/`](sunum/) · 📊 **Raw data:** [`results/raw_runs.csv`](results/raw_runs.csv)

<p align="center">
  <img src="figures/fig4_tradeoff_accuracy_energy.png" width="48%" alt="Accuracy versus training energy">
  <img src="figures/fig5_memory_vram.png" width="48%" alt="Analytical versus measured GPU memory">
</p>

## Key findings

| | Finding |
|---|---|
| ⏱️ **Time is Θ(n)** | Training time grows linearly with the data size: fitted exponents *b* in *T = c·nᵇ* are 0.95–1.04 and every 95% CI contains 1. Peak VRAM is independent of *n*. |
| 🧮 **FLOPs ≠ cost** | MobileNetV2 needs **6× fewer FLOPs** than ResNet-18 but trains **1.2–1.5× slower**, uses **3× more VRAM** and **1.5× more energy**: its depthwise layers are memory-bound (1.4 vs 12.7 TFLOP/s achieved). |
| 🧠 **Memory = activations** | Peak training VRAM follows the analytical model *M ≈ 12P + B·A·2 bytes* (Pearson *r* = 0.98) and is dominated by the activation term, not by the parameter count. |
| ⚡ **Energy ≠ constant × time** | Average GPU power ranges from 19 W (MLP, barely above the 16.7 W idle power) to 68 W, so energy must be measured, not inferred from run time. |
| 🎯 **Accuracy has a price** | ResNet-18 reaches 92.2 % but a VGG-style CNN reaches 90.6 % with **3.1× less energy**; each extra accuracy point of ResNet-18 costs 5.5 kJ. |
| 📱 **Latency follows depth** | Online (batch-1) latency tracks the number of layers (1.1 ms → 13.9 ms), not the FLOPs. Small models are fast enough on a CPU. |

## Results at *n* = 50 000 (mean ± std over 5 seeds)

| Model | Params | MACs / img | Accuracy | Train time | GPU energy | Peak VRAM | Latency (B=1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 3.81 M | 3.8 M | 59.29 ± 0.20 % | 30.6 s | 0.59 kJ | 46 MB | 1.30 ms |
| SmallCNN | 0.55 M | 6.1 M | 81.11 ± 0.19 % | 28.8 s | 0.90 kJ | 40 MB | 1.07 ms |
| MediumCNN | 1.15 M | 152.8 M | 90.61 ± 0.23 % | 62.6 s | 4.25 kJ | 163 MB | 2.20 ms |
| MobileNetV2 | 2.30 M | 91.2 M | 90.47 ± 0.12 % | 292.1 s | 19.71 kJ | 1245 MB | 13.87 ms |
| ResNet-18 | 11.17 M | 555.4 M | **92.25 ± 0.05 %** | 196.4 s | 13.21 kJ | 410 MB | 6.65 ms |

15 epochs, batch 128, SGD + one-cycle, bfloat16, RTX 4060 Laptop GPU. The whole study
(100 training runs) used 156.7 Wh and emitted 74.4 g CO₂-eq on the Turkish grid.

## Extension experiments

Three follow-up experiments test the mechanisms behind the main findings
([`src/run_extensions.py`](src/run_extensions.py), [`src/cpu_deploy_bench.py`](src/cpu_deploy_bench.py)).

<p align="center"><img src="figures/fig10_batch_sweep.png" width="96%" alt="Batch-size sweep"></p>

- **Batch size and the memory model** (B = 32…512, 3 seeds): peak VRAM is linear in B (R² ≥ 0.9998 for the CNNs)
  and its slope — the memory one extra image costs — matches the analytical activation term 2A (Pearson *r* = 0.98).
  Larger batches amortise the per-step overhead: MLP throughput grows 15.8×, ResNet-18 saturates at B ≈ 128.
- **Energy-to-accuracy** (accuracy after every epoch, 3 seeds): MediumCNN reaches 90 % test accuracy with
  **3.9 kJ**, ResNet-18 with **11.1 kJ** (2.9× more), MobileNetV2 with 15.3 kJ.
- **CPU deployment** (PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8 static quantisation):

| Model | PyTorch FP32 | ORT FP32 | ORT INT8 | INT8 speed-up | Accuracy change | Size |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 0.033 ms | 0.024 ms | 0.011 ms | 2.9× | +0.02 pt | 3.9× smaller |
| SmallCNN | 0.128 ms | 0.037 ms | 0.047 ms | 2.7× | +0.07 pt | 3.9× smaller |
| MediumCNN | 1.232 ms | 1.189 ms | 0.208 ms | 5.9× | −0.02 pt | 3.9× smaller |
| MobileNetV2 | 6.506 ms | 1.183 ms | 0.374 ms | **17.4×** | 0.00 pt | 3.4× smaller |
| ResNet-18 | 4.010 ms | 2.107 ms | 0.949 ms | 4.2× | −0.09 pt | 4.0× smaller |

  CPU time per image at batch 250 on 14 threads. With a deployment runtime, MobileNetV2 becomes 2.5× faster than
  ResNet-18 on the CPU — the opposite of its GPU training behaviour.

The measurement overhead itself was quantified too: the 50 ms sampler and CodeCarbon slow down launch-bound models
by up to 39 % (SmallCNN) and compute-bound ones by < 3 %; model rankings are unaffected (see the paper, Sec. V-L).

## Method

- **Models:** MLP, SmallCNN, VGG-style MediumCNN, MobileNetV2 and ResNet-18 (CIFAR variants), [`src/models.py`](src/models.py).
- **Protocol:** 4 stratified training-set sizes (5k, 12.5k, 25k, 50k) × 5 seeds × 5 models = **100 runs**; the
  same seed gives every model the same subset; model order is shuffled to spread thermal drift; an unrecorded
  warm-up run absorbs CUDA/cuDNN initialisation.
- **Isolation:** the whole dataset lives on the GPU and augmentation is vectorised there, so the CPU data loader
  does not pollute the measurement.
- **Measurements** ([`src/measure.py`](src/measure.py)):
  time with `cuda.synchronize()`, peak RAM (psutil sampling), peak VRAM (PyTorch allocator and NVML),
  **GPU energy from the NVML hardware energy counter**, and CPU/GPU/RAM energy + CO₂ from CodeCarbon.
- **Theory** ([`src/complexity.py`](src/complexity.py)): parameters, MACs and activations per image are computed
  with forward hooks; training work *W = 3·F·n·E*, memory *M = 12P + 2BA*.
- **Statistics** ([`src/analyze.py`](src/analyze.py)): mean ± std, log–log scaling exponents with 95% CIs,
  Welch t-tests, Pareto front. Every number in the paper is generated from the raw CSV (`paper/numbers.tex`).

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python src\run_experiments.py --config configs\quick.yaml   # 1-minute smoke test
.venv\Scripts\python src\run_experiments.py --config configs\main.yaml    # full study, ~1.5 h on an RTX 4060 Laptop
.venv\Scripts\python src\analyze.py                                       # statistics, figures, LaTeX tables

.venv\Scripts\python src\run_extensions.py --config configs\extensions.yaml  # extension experiments, ~2 h
.venv\Scripts\python src\cpu_deploy_bench.py                                 # CPU / ONNX / INT8, ~15 min
.venv\Scripts\python src\analyze_extensions.py
```

CIFAR-10 (170 MB) is downloaded automatically on the first run. The drivers are resumable: if a run is
interrupted, start it again and it continues where it stopped. Keep a laptop on mains power while measuring.

### With Docker

The image contains PyTorch 2.6 + CUDA 12.4 and every measurement tool, so the study runs the same way on any machine:

```bash
docker build -t bym303-dl-cost .
docker run --rm bym303-dl-cost pytest -q                                   # unit tests (CPU is enough)
docker run --rm --gpus all -v "$PWD/results:/workspace/results" bym303-dl-cost \
       python src/run_experiments.py --config configs/main.yaml               # full study on an NVIDIA GPU
```

GPU access inside the container needs the NVIDIA Container Toolkit (Linux) or Docker Desktop with WSL 2 (Windows).
Absolute timings and energy depend on the hardware; the protocol, scaling exponents and memory model do not.

### Tests and the results site

Unit tests (no GPU or dataset needed) run on every push via GitHub Actions:

```powershell
pip install -r requirements-dev.txt
pytest -q
```

The interactive results page is generated from `results/` by `src/build_site.py` and published to GitHub Pages
by the `pages` workflow. To view it locally: `python src/build_site.py`, then open `site/index.html`.

## Repository layout

```
src/
  models.py                 the five architectures
  complexity.py             analytical parameters / MACs / activations (forward hooks)
  data.py                   CIFAR-10 loading, stratified subsets, GPU augmentation
  measure.py                time, RAM, VRAM, NVML energy, CodeCarbon wrapper
  config.py                 YAML configuration for the drivers
  run_experiments.py        main study (100 runs) -> results/raw_runs.csv
  analyze.py                statistics, scaling fits, figures, LaTeX tables
  run_extensions.py         batch-size sweep, inference batch sweep, accuracy curves
  cpu_deploy_bench.py       CPU deployment: PyTorch vs ONNX Runtime FP32 vs INT8
  analyze_extensions.py     figures, tables and numbers of the extension experiments
  build_site.py             data file of the interactive results site
  bench_precision_layout.py fp16 vs bf16, NCHW vs channels-last micro-benchmark
configs/                    YAML configurations
site/                       interactive results page (GitHub Pages)
Dockerfile                  reproducible environment (PyTorch 2.6 + CUDA 12.4)
tests/                      pytest unit tests (cost model, data, measurement, statistics)
results/                    raw measurements, summaries, scaling exponents, system info
figures/                    all figures (PNG and PDF)
paper/                      IEEE paper: LaTeX source, generated numbers/tables, compiled PDF
sunum/                      presentation in Turkish (PowerPoint, PDF, speaker notes)
docs/                       review guide for the group (Turkish)
```

## Environment

Intel Core i7-12700H · 32 GB RAM · NVIDIA RTX 4060 Laptop (8 GB, 100 W) · Windows 11 ·
Python 3.12.10 · PyTorch 2.6.0 + CUDA 12.4 · cuDNN 9.1 · CodeCarbon 3.3.3 · ONNX Runtime 1.32.
Exact versions: [`results/system_info.json`](results/system_info.json).

## Authors

BYM303 Algorithm Analysis course project, Department of Software Engineering,
Istanbul Health and Technology University (2026–2027 Fall).

| Student No | Name |
|---|---|
| 240609043 | Baran Kemal Kılıç |
| 240609009 | İrem Serra Onmaz |
| 240609050 | Nihat Güney |
| 240609014 | Süleyman Canberk Eğriboz |

If you use this work, please cite it via [`CITATION.cff`](CITATION.cff). Released under the [MIT License](LICENSE).
