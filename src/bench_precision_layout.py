"""
Micro-benchmark: numeric precision (fp16 / bf16) x memory layout (NCHW / channels-last).

Same model, same FLOPs, different implementation choices. The result
(results/precision_layout_benchmark.txt) is why every experiment uses bfloat16
autocast with channels-last tensors.

    python src/bench_precision_layout.py
"""
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model  # noqa: E402

STEPS_PER_EPOCH = 391  # 50 000 images / batch 128


def time_step(name, channels_last, dtype, warmup=15, iters=50):
    model = build_model(name).to("cuda")
    x = torch.randn(128, 3, 32, 32, device="cuda")
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 10, (128,), device="cuda")
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    loss_fn = nn.CrossEntropyLoss()

    def step():
        with torch.autocast("cuda", dtype=dtype):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main():
    torch.backends.cudnn.benchmark = True
    for name in ["ResNet18", "MobileNetV2", "MediumCNN"]:
        for channels_last in [True, False]:
            for dtype in [torch.float16, torch.bfloat16]:
                dt = time_step(name, channels_last, dtype)
                print(f"{name:12s} cl={channels_last!s:5s} {str(dtype):15s} {dt * 1000:7.2f} ms/iter "
                      f"-> {dt * STEPS_PER_EPOCH:6.1f} s/epoch", flush=True)


if __name__ == "__main__":
    main()
