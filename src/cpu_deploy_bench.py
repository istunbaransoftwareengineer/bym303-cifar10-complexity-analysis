"""
CPU deployment benchmark: PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8.

For every trained model (seed-0 checkpoint written by run_extensions.py) it
  1. exports the network to ONNX (opset 17),
  2. builds an INT8 model with ONNX Runtime static post-training quantisation
     (QDQ format, per-channel weights, calibrated on 512 training images),
  3. measures on the CPU: batched time per image (B = 250), batch-1 latency,
     test accuracy on the full 10k test set, model file size, peak RAM and the
     CodeCarbon CPU energy estimate.

The GPU is not used. Run it when nothing else is running, because it measures
CPU time.

    python src/cpu_deploy_bench.py
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, os.path.dirname(__file__))
from data import load_cifar10, normalize  # noqa: E402
from measure import GPU, Phase, make_tracker  # noqa: E402
from models import MODEL_REGISTRY, build_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Calibration(CalibrationDataReader):
    def __init__(self, x: np.ndarray, batch: int = 64):
        self.batches = iter([x[i:i + batch] for i in range(0, len(x), batch)])

    def get_next(self):
        b = next(self.batches, None)
        return None if b is None else {"x": b}


class Runner:
    """Uniform interface: run(x) -> logits (numpy) for torch and ONNX Runtime."""

    def __init__(self, kind, model=None, path=None, threads=14):
        self.kind = kind
        if kind == "torch":
            self.model = model.eval()
        else:
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

    def run(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "torch":
            with torch.inference_mode():
                return self.model(torch.from_numpy(x)).numpy()
        return self.sess.run(None, {"x": x})[0]


def timed_batches(runner, x, batch, min_seconds):
    runner.run(x[:batch])  # warm-up
    done, t0 = 0, time.perf_counter()
    while done < len(x) or time.perf_counter() - t0 < min_seconds:
        i = done % len(x)
        runner.run(x[i:i + batch])
        done += batch
    return (time.perf_counter() - t0) / done * 1000, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY))
    ap.add_argument("--checkpoints", default=os.path.join(ROOT, "checkpoints"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ext_cpu_deploy.csv"))
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--bench-images", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--min-seconds", type=float, default=3.0)
    ap.add_argument("--latency-images", type=int, default=200)
    ap.add_argument("--calib-images", type=int, default=512)
    cfg = ap.parse_args()

    torch.set_num_threads(cfg.threads)
    data = load_cifar10(os.path.join(ROOT, "data"), device="cpu")
    x_test = normalize(data["x_test"]).numpy().astype(np.float32)
    y_test = data["y_test"].numpy()
    rng = np.random.default_rng(0)
    calib_idx = rng.choice(data["x_train"].shape[0], cfg.calib_images, replace=False)
    x_calib = normalize(data["x_train"][torch.from_numpy(calib_idx)]).numpy().astype(np.float32)
    x_bench = x_test[:cfg.bench_images]

    gpu = GPU(0)  # only used so Phase can sample the process RSS; the GPU stays idle
    tracker = make_tracker(os.path.dirname(cfg.out))
    onnx_dir = os.path.join(cfg.checkpoints, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    rows = []
    for name in cfg.models:
        model = build_model(name)
        ckpt = os.path.join(cfg.checkpoints, f"{name}.pt")
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()

        fp32_path = os.path.join(onnx_dir, f"{name}_fp32.onnx")
        pre_path = os.path.join(onnx_dir, f"{name}_pre.onnx")
        int8_path = os.path.join(onnx_dir, f"{name}_int8.onnx")
        torch.onnx.export(model, torch.from_numpy(x_test[:1]), fp32_path, input_names=["x"],
                          output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17)
        quant_pre_process(fp32_path, pre_path)
        quantize_static(pre_path, int8_path, Calibration(x_calib), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)

        variants = [
            ("PyTorch FP32", Runner("torch", model=model), os.path.getsize(ckpt)),
            ("ONNX Runtime FP32", Runner("ort", path=fp32_path, threads=cfg.threads), os.path.getsize(fp32_path)),
            ("ONNX Runtime INT8", Runner("ort", path=int8_path, threads=cfg.threads), os.path.getsize(int8_path)),
        ]
        for label, runner, size in variants:
            logits = np.concatenate([runner.run(x_test[i:i + 500]) for i in range(0, len(x_test), 500)])
            acc = float((logits.argmax(1) == y_test).mean())
            with Phase(gpu, tracker, f"cpu_{name}_{label}", device="cpu") as ph:
                ms_img, n_imgs = timed_batches(runner, x_bench, cfg.batch, cfg.min_seconds)
            for i in range(5):
                runner.run(x_test[i:i + 1])
            t0 = time.perf_counter()
            for i in range(cfg.latency_images):
                runner.run(x_test[i:i + 1])
            lat = (time.perf_counter() - t0) / cfg.latency_images * 1000
            r = ph.result
            row = {
                "model": name, "variant": label, "accuracy": acc, "ms_per_img_batch": ms_img,
                "latency_b1_ms": lat, "model_size_mb": size / 2**20,
                "cpu_energy_mj_per_img": r.get("cc_cpu_energy_j", float("nan")) / n_imgs * 1000,
                "total_energy_mj_per_img": r.get("cc_total_energy_j", float("nan")) / n_imgs * 1000,
                "cpu_util_avg": r["cpu_util_avg"], "peak_ram_mb": r["peak_ram_mb"],
                "rss_now_mb": psutil.Process().memory_info().rss / 2**20,
            }
            rows.append(row)
            print(f"{name:12s} {label:18s} acc={acc:.4f} {ms_img:7.3f} ms/img  lat={lat:6.2f} ms  "
                  f"size={row['model_size_mb']:6.2f} MB", flush=True)
            del runner
    with open(cfg.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if tracker is not None:
        try:
            tracker.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
