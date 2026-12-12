"""
Extension experiments (second phase of the study).

A) Batch-size sweep  - n = 50k, B in {32, 64, 128, 256, 512}, a few epochs, 3 seeds.
   Measures time / GPU energy per epoch, throughput and peak VRAM as a function of B.
   Purpose: test the B*A activation term of the memory model directly (VRAM should be
   linear in B with slope ~ A * bytes per value) and show how batching amortises the
   fixed per-step overhead that dominated the small models.

B) Inference batch sweep - batch 1 ... 1024 on the GPU for each trained model:
   throughput, energy per image and VRAM as a function of the inference batch.

C) Accuracy curves - n = 50k, B = 128, 15 epochs (the main protocol), 3 seeds, test
   accuracy after every epoch. The evaluation itself is excluded from the time and
   energy counters, so we obtain time-to-accuracy and energy-to-accuracy.
   The seed-0 weights are saved to checkpoints/ for the CPU deployment benchmark.

Output (resumable, one CSV per experiment):
    results/ext_batch_sweep.csv, results/ext_infer_batch.csv, results/ext_accuracy_curves.csv

    python src/run_extensions.py --config configs/extensions.yaml
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from config import parse_with_config  # noqa: E402
from data import augment, load_cifar10, normalize  # noqa: E402
from measure import GPU, Phase, make_tracker  # noqa: E402
from models import MODEL_REGISTRY, build_model  # noqa: E402
from run_experiments import classification_metrics, predict, set_seed, system_info  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = "cuda"


# --------------------------------------------------------------------------- #
def append_row(path, row):
    new = not os.path.exists(path)
    if not new:
        with open(path, newline="") as f:
            old = list(csv.DictReader(f))
        fieldnames = list(old[0].keys()) if old else list(row.keys())
        extra = [k for k in row if k not in fieldnames]
        if extra:  # a new column appeared: rewrite the file with the wider header
            fieldnames += extra
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(old)
    else:
        fieldnames = list(row.keys())
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def done_keys(path, keys):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {tuple(r[k] for k in keys) for r in csv.DictReader(f)}


def make_training(model_name, n, epochs, batch, lr):
    model = build_model(model_name).to(DEV, memory_format=torch.channels_last)
    steps = (n + batch - 1) // batch
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps,
                                                pct_start=0.25)
    return model, opt, sched, steps


def train_epoch(model, opt, sched, loss_fn, x_tr, y_tr, idx, batch, steps, gen):
    perm = idx[torch.randperm(len(idx), device=DEV, generator=gen)]
    loss_sum = torch.zeros((), device=DEV)
    for b in range(steps):
        bi = perm[b * batch:(b + 1) * batch]
        xb = normalize(augment(x_tr[bi], gen)).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(xb), y_tr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        loss_sum += loss.detach() * bi.numel()
    return loss_sum


def warm_up(models, batches, data):
    """cuDNN auto-tunes every new tensor shape once; do it before anything is measured."""
    gen = torch.Generator(device=DEV).manual_seed(999)
    loss_fn = nn.CrossEntropyLoss()
    n = data["x_train"].shape[0]
    for m in models:
        for b in batches:
            model, opt, sched, _ = make_training(m, n, 1, b, 0.01)
            for size in (b, n % b or b):
                for _ in range(3):
                    bi = torch.randint(0, n, (size,), device=DEV, generator=gen)
                    xb = normalize(augment(data["x_train"][bi], gen)).contiguous(memory_format=torch.channels_last)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = loss_fn(model(xb), data["y_train"][bi])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            del model, opt
            torch.cuda.empty_cache()
    torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
def batch_sweep_run(cfg, data, gpu, tracker, model_name, batch, seed):
    set_seed(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x_tr, y_tr = data["x_train"], data["y_train"]
    idx = torch.arange(x_tr.shape[0], device=DEV)
    n = len(idx)
    lr = cfg.lr * (batch / 128) ** 0.5  # square-root LR scaling keeps large batches stable
    model, opt, sched, steps = make_training(model_name, n, cfg.sweep_epochs, batch, lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    with Phase(gpu, tracker, "sweep") as ph:
        for _ in range(cfg.sweep_epochs):
            train_epoch(model, opt, sched, loss_fn, x_tr, y_tr, idx, batch, steps, gen)
    r = ph.result
    model.eval()
    logits = predict(model, data["x_test"], 1000)
    diverged = not bool(torch.isfinite(logits).all())  # a large batch with a large LR can blow up
    acc = float("nan") if diverged else float((logits.argmax(1) == data["y_test"]).float().mean())
    row = {
        "model": model_name, "batch_size": batch, "seed": seed, "epochs": cfg.sweep_epochs, "lr": lr,
        "steps_per_epoch": steps,
        "time_per_epoch_s": r["time_s"] / cfg.sweep_epochs,
        "gpu_energy_per_epoch_j": r["gpu_energy_j"] / cfg.sweep_epochs,
        "throughput_img_s": n * cfg.sweep_epochs / r["time_s"],
        "time_per_step_ms": r["time_s"] / (steps * cfg.sweep_epochs) * 1000,
        "gpu_power_avg_w": r["gpu_power_avg_w"],
        "gpu_util_avg": r["gpu_util_avg"],
        "peak_vram_torch_mb": r["peak_vram_torch_mb"],
        "peak_vram_nvml_mb": r["peak_vram_nvml_mb"],
        "cc_total_energy_per_epoch_j": r.get("cc_total_energy_j", float("nan")) / cfg.sweep_epochs,
        "accuracy_after_sweep": acc,
        "diverged": diverged,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    return row, model


@torch.inference_mode()
def infer_batch_sweep(model, model_name, seed, data, gpu, sizes, min_seconds):
    rows = []
    x = data["x_test"]
    m = x.shape[0]
    for bs in sizes:
        for i in range(3):  # warm-up for this shape
            predict(model, x[i * bs % m:i * bs % m + bs], bs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        alloc0 = torch.cuda.memory_allocated()
        e0, t0 = gpu.energy_mj(), time.perf_counter()
        done, pos = 0, 0
        while time.perf_counter() - t0 < min_seconds or done < bs * 3:
            if pos + bs > m:
                pos = 0
            predict(model, x[pos:pos + bs], bs)
            torch.cuda.synchronize()
            pos += bs
            done += bs
        dt = time.perf_counter() - t0
        e = (gpu.energy_mj() - e0) / 1000
        rows.append({
            "model": model_name, "seed": seed, "infer_batch": bs, "images": done, "time_s": dt,
            "ms_per_img": dt / done * 1000, "throughput_img_s": done / dt,
            "gpu_energy_mj_per_img": e / done * 1000, "gpu_power_avg_w": e / dt,
            "peak_vram_torch_mb": (torch.cuda.max_memory_allocated() - alloc0) / 2**20,
        })
    return rows


# --------------------------------------------------------------------------- #
def curve_run(cfg, data, gpu, model_name, seed, ckpt_dir):
    set_seed(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x_tr, y_tr = data["x_train"], data["y_train"]
    idx = torch.arange(x_tr.shape[0], device=DEV)
    n, batch, epochs = len(idx), cfg.curve_batch, cfg.curve_epochs
    model, opt, sched, steps = make_training(model_name, n, epochs, batch, cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    rows, cum_t, cum_e = [], 0.0, 0.0
    for ep in range(1, epochs + 1):
        model.train()
        torch.cuda.synchronize()
        t0, e0 = time.perf_counter(), gpu.energy_mj()
        loss_sum = train_epoch(model, opt, sched, loss_fn, x_tr, y_tr, idx, batch, steps, gen)
        torch.cuda.synchronize()
        cum_t += time.perf_counter() - t0
        cum_e += (gpu.energy_mj() - e0) / 1000
        model.eval()  # evaluation is outside the time / energy counters
        met = classification_metrics(predict(model, data["x_test"], 1000), data["y_test"])
        rows.append({"model": model_name, "seed": seed, "epoch": ep, "cum_train_time_s": cum_t,
                     "cum_gpu_energy_j": cum_e, "train_loss": float(loss_sum) / n,
                     "test_accuracy": met["accuracy"], "test_f1_macro": met["f1_macro"]})
    if seed == cfg.curve_save_seed:
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(model.float().state_dict(), os.path.join(ckpt_dir, f"{model_name}.pt"))
    return rows


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--sweep-batches", nargs="+", type=int, default=[32, 64, 128, 256, 512])
    ap.add_argument("--sweep-epochs", type=int, default=3)
    ap.add_argument("--infer-batches", nargs="+", type=int, default=[1, 16, 64, 256, 1024])
    ap.add_argument("--infer-min-seconds", type=float, default=2.0)
    ap.add_argument("--curve-epochs", type=int, default=15)
    ap.add_argument("--curve-batch", type=int, default=128)
    ap.add_argument("--curve-save-seed", type=int, default=0)
    ap.add_argument("--parts", nargs="+", default=["sweep", "curves"], choices=["sweep", "curves"])
    ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--checkpoints", default=os.path.join(ROOT, "checkpoints"))
    cfg = parse_with_config(ap)

    assert torch.cuda.is_available(), "CUDA GPU is required"
    torch.backends.cudnn.benchmark = True
    os.makedirs(cfg.out, exist_ok=True)
    gpu = GPU(0)
    info = system_info(gpu)
    info["protocol"] = {k: v for k, v in vars(cfg).items()}
    with open(os.path.join(cfg.out, "ext_system_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    data = load_cifar10(os.path.join(ROOT, "data"))
    tracker = make_tracker(cfg.out)

    print("Warm-up (cuDNN autotuning for every model x batch size) ...", flush=True)
    warm_up(cfg.models, sorted(set(cfg.sweep_batches + [cfg.curve_batch])), data)

    t_begin = time.time()
    if "sweep" in cfg.parts:
        path = os.path.join(cfg.out, "ext_batch_sweep.csv")
        ipath = os.path.join(cfg.out, "ext_infer_batch.csv")
        done = done_keys(path, ("model", "batch_size", "seed"))
        jobs = [(m, b, s) for s in cfg.seeds for m in cfg.models for b in cfg.sweep_batches
                if (m, str(b), str(s)) not in done]
        print(f"Batch sweep: {len(jobs)} runs to do", flush=True)
        for k, (m, b, s) in enumerate(jobs, 1):
            row, model = batch_sweep_run(cfg, data, gpu, tracker, m, b, s)
            append_row(path, row)
            if b == cfg.curve_batch:  # inference sweep once per (model, seed)
                for r in infer_batch_sweep(model, m, s, data, gpu, cfg.infer_batches, cfg.infer_min_seconds):
                    append_row(ipath, r)
            del model
            torch.cuda.empty_cache()
            print(f"[sweep {k:2d}/{len(jobs)}] {m:12s} B={b:4d} seed={s} "
                  f"t/epoch={row['time_per_epoch_s']:6.2f}s E/epoch={row['gpu_energy_per_epoch_j']:7.0f}J "
                  f"VRAM={row['peak_vram_torch_mb']:6.0f}MB | {(time.time()-t_begin)/60:5.1f} min", flush=True)
            time.sleep(cfg.pause)

    if "curves" in cfg.parts:
        path = os.path.join(cfg.out, "ext_accuracy_curves.csv")
        done = done_keys(path, ("model", "seed"))
        jobs = [(m, s) for s in cfg.seeds for m in cfg.models if (m, str(s)) not in done]
        print(f"Accuracy curves: {len(jobs)} runs to do", flush=True)
        for k, (m, s) in enumerate(jobs, 1):
            rows = curve_run(cfg, data, gpu, m, s, cfg.checkpoints)
            for r in rows:
                append_row(path, r)
            torch.cuda.empty_cache()
            print(f"[curve {k:2d}/{len(jobs)}] {m:12s} seed={s} final acc={rows[-1]['test_accuracy']:.4f} "
                  f"T={rows[-1]['cum_train_time_s']:6.1f}s E={rows[-1]['cum_gpu_energy_j']:7.0f}J "
                  f"| {(time.time()-t_begin)/60:5.1f} min", flush=True)
            time.sleep(cfg.pause)

    if tracker is not None:
        try:
            tracker.stop()
        except Exception:
            pass
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
