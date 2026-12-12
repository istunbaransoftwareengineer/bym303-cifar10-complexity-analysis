"""
Analysis of the extension experiments (run_extensions.py, cpu_deploy_bench.py).

    python src/analyze_extensions.py

Produces figures/fig10-fig13, paper/tables/tab_ext_*.tex and paper/numbers_ext.tex.

* Batch sweep   - peak VRAM is fitted as VRAM(B) = a + s*B. The slope s is the memory one
                  extra image costs and is compared with the analytical activation term A*2 bytes.
* Inference     - energy per image and throughput as a function of the inference batch.
* Curves        - time-to-accuracy and energy-to-accuracy for thresholds of 80/85/90 %.
* CPU deploy    - PyTorch FP32 vs ONNX Runtime FP32 vs ONNX Runtime INT8.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import analyze as base  # noqa: E402  (shared style, colours, save())
from analyze import COL_W, COLORS, INK2, MARKERS, MUTED, ORDER, SHORT, TICK  # noqa: E402

plt = base.plt
RES, TAB, PAPER = base.RES, base.TAB, base.PAPER
THRESHOLDS = (0.80, 0.85, 0.90)
VARIANTS = ["PyTorch FP32", "ONNX Runtime FP32", "ONNX Runtime INT8"]


def read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


# --------------------------------------------------------------------------- #
def batch_memory_fit(sweep, comp):
    rows = []
    for m in ORDER:
        d = sweep[sweep.model == m]
        if d.batch_size.nunique() < 2:
            continue
        r = stats.linregress(d.batch_size, d.peak_vram_torch_mb)
        theo = comp.loc[m, "activations_per_sample"] * 2 / 2**20
        g = d.groupby("batch_size")
        thr = g.throughput_img_s.mean()
        e = g.gpu_energy_per_epoch_j.mean()
        rows.append({"model": m, "slope_mb_per_img": r.slope, "intercept_mb": r.intercept, "r2": r.rvalue**2,
                     "theory_mb_per_img": theo, "ratio": r.slope / theo,
                     "vram_bmin": g.peak_vram_torch_mb.mean().iloc[0],
                     "vram_bmax": g.peak_vram_torch_mb.mean().iloc[-1],
                     "thr_gain": thr.iloc[-1] / thr.iloc[0], "energy_ratio": e.iloc[-1] / e.iloc[0],
                     "bmin": int(thr.index[0]), "bmax": int(thr.index[-1])})
    return pd.DataFrame(rows).set_index("model")


def fig_batch_sweep(sweep):
    g = sweep.groupby(["model", "batch_size"])
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2.05, 2.25))
    panels = [("peak_vram_torch_mb", "Peak VRAM (MB, log)", "(a) Training memory vs. batch"),
              ("throughput_img_s", "Training throughput (img/s, log)", "(b) Throughput vs. batch"),
              ("gpu_energy_per_epoch_j", "GPU energy per epoch (J, log)", "(c) Energy per epoch vs. batch")]
    for ax, (col, ylab, title) in zip(axes, panels):
        for m in ORDER:
            if m not in mean.index.get_level_values(0):
                continue
            mu, sd = mean.loc[m], std.loc[m]
            ax.errorbar(mu.index, mu[col], yerr=sd[col], color=COLORS[m], marker=MARKERS[m], ms=3.5, lw=1.3,
                        capsize=1.5, mec="white", mew=0.5, label=m)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(sorted(sweep.batch_size.unique()))
        ax.set_xticklabels([str(b) for b in sorted(sweep.batch_size.unique())])
        ax.set_xlabel("Batch size B")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    base.save(fig, "fig10_batch_sweep")


def fig_infer_batch(inf):
    g = inf.groupby(["model", "infer_batch"]).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    labels = []
    for m in ORDER:
        if m not in g.index.get_level_values(0):
            continue
        d = g.loc[m]
        ax.plot(d.index, d.gpu_energy_mj_per_img, color=COLORS[m], marker=MARKERS[m], ms=4, mec="white", mew=0.5,
                label=m)
        labels.append((d.index[-1], d.gpu_energy_mj_per_img.iloc[-1], m))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted(inf.infer_batch.unique()))
    ax.set_xticklabels([str(b) for b in sorted(inf.infer_batch.unique())])
    ax.set_xlabel("Inference batch size")
    ax.set_ylabel("GPU energy per image (mJ, log)")
    ax.set_title("Batching amortises the per-call overhead", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    base.save(fig, "fig13_inference_batch")


def time_energy_to_accuracy(curves):
    rows = []
    for (m, s), d in curves.groupby(["model", "seed"]):
        d = d.sort_values("epoch")
        row = {"model": m, "seed": s, "final_acc": d.test_accuracy.iloc[-1],
               "total_energy_j": d.cum_gpu_energy_j.iloc[-1], "total_time_s": d.cum_train_time_s.iloc[-1]}
        for t in THRESHOLDS:
            hit = d[d.test_accuracy >= t]
            k = int(round(t * 100))
            row[f"epoch_{k}"] = hit.epoch.iloc[0] if len(hit) else np.nan
            row[f"energy_{k}_j"] = hit.cum_gpu_energy_j.iloc[0] if len(hit) else np.nan
            row[f"time_{k}_s"] = hit.cum_train_time_s.iloc[0] if len(hit) else np.nan
        rows.append(row)
    per_seed = pd.DataFrame(rows)
    # a threshold counts as reached only if every seed reaches it
    agg = per_seed.groupby("model").agg(lambda c: c.mean() if c.notna().all() else np.nan)
    return per_seed, agg.drop(columns="seed")


def fig_curves(curves):
    g = curves.groupby(["model", "epoch"]).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    for m in ORDER:
        if m not in g.index.get_level_values(0):
            continue
        d = g.loc[m]
        ax.plot(d.cum_gpu_energy_j / 1000, d.test_accuracy * 100, color=COLORS[m], marker=MARKERS[m], ms=3,
                mec="white", mew=0.4, lw=1.4, label=m)
    for t in THRESHOLDS:
        ax.axhline(t * 100, color=MUTED, lw=0.6, ls=":")
        ax.annotate(f"{int(t*100)}%", (0.02, t * 100), xycoords=("axes fraction", "data"), xytext=(0, 2),
                    textcoords="offset points", fontsize=6, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative training GPU energy (kJ, log)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Energy-to-accuracy (one marker per epoch)", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    base.save(fig, "fig11_energy_to_accuracy")


def fig_cpu(cpu):
    ms = [m for m in ORDER if m in cpu.model.values]
    x = np.arange(len(ms))
    w = 0.27
    colors = {"PyTorch FP32": "#86b6ef", "ONNX Runtime FP32": "#2a78d6", "ONNX Runtime INT8": "#eb6834"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for i, v in enumerate(VARIANTS):
        vals = [cpu[(cpu.model == m) & (cpu.variant == v)].ms_per_img_batch.iloc[0] for m in ms]
        ax.bar(x + (i - 1) * w, vals, w - 0.02, color=colors[v], label=v)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([TICK[m] for m in ms], fontsize=6.5)
    ax.set_ylabel("CPU time per image (ms, log)")
    ax.set_title("CPU deployment: PyTorch vs ONNX Runtime vs INT8", loc="left")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    base.save(fig, "fig12_cpu_deployment")


# --------------------------------------------------------------------------- #
def fmt(v, f="{:.2f}"):
    return "--" if pd.isna(v) else f.format(v)


def main():
    comp = pd.read_csv(os.path.join(RES, "model_complexity.csv")).set_index("model")
    sweep, inf, curves, cpu = (read(f) for f in ("ext_batch_sweep.csv", "ext_infer_batch.csv",
                                                 "ext_accuracy_curves.csv", "ext_cpu_deploy.csv"))
    L = ["% AUTO-GENERATED by src/analyze_extensions.py - do not edit by hand"]

    def cmd(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    if sweep is not None:
        fit = batch_memory_fit(sweep, comp)
        fit.to_csv(os.path.join(RES, "ext_batch_memory_fit.csv"))
        fig_batch_sweep(sweep)
        lines = [r"\begin{tabular}{lccccc}", r"\toprule",
                 r"Model & $s$ (MB/img) & $2A$ (MB/img) & $R^2$ & Thr.\ gain & $E_{epoch}$ ratio \\", r"\midrule"]
        for m, r in fit.iterrows():
            lines.append(f"{m} & {r.slope_mb_per_img:.3f} & {r.theory_mb_per_img:.3f} & {r.r2:.3f} & "
                         f"{r.thr_gain:.1f}$\\times$ & {r.energy_ratio:.2f} \\\\")
            s = SHORT[m]
            cmd(f"slope{s}", f"{r.slope_mb_per_img:.3f}")
            cmd(f"slopetheo{s}", f"{r.theory_mb_per_img:.3f}")
            cmd(f"sloperatio{s}", f"{r.ratio:.2f}")
            cmd(f"sloperr{s}", f"{r.r2:.3f}")
            cmd(f"thrgain{s}", f"{r.thr_gain:.1f}")
            cmd(f"eratio{s}", f"{r.energy_ratio:.2f}")
            cmd(f"vrambmax{s}", f"{r.vram_bmax:.0f}")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "tab_ext_batch.tex"), "w").write("\n".join(lines))
        pr = stats.pearsonr(fit.theory_mb_per_img, fit.slope_mb_per_img)
        cmd("slopecorr", f"{pr.statistic:.3f}")
        cmd("bmin", f"{int(fit.bmin.iloc[0])}")
        cmd("bmax", f"{int(fit.bmax.iloc[0])}")

    if inf is not None:
        fig_infer_batch(inf)
        g = inf.groupby(["model", "infer_batch"]).mean(numeric_only=True)
        for m in ORDER:
            if m in g.index.get_level_values(0):
                d = g.loc[m]
                cmd(f"inferone{SHORT[m]}", f"{d.gpu_energy_mj_per_img.iloc[0]:.1f}")
                cmd(f"infermax{SHORT[m]}", f"{d.gpu_energy_mj_per_img.iloc[-1]:.2f}")
                cmd(f"infergain{SHORT[m]}", f"{d.gpu_energy_mj_per_img.iloc[0] / d.gpu_energy_mj_per_img.iloc[-1]:.0f}")
        g.reset_index().to_csv(os.path.join(RES, "ext_infer_batch_summary.csv"), index=False)

    if curves is not None:
        fig_curves(curves)
        per_seed, agg = time_energy_to_accuracy(curves)
        agg.to_csv(os.path.join(RES, "ext_energy_to_accuracy.csv"))
        lines = [r"\begin{tabular}{lcccc}", r"\toprule",
                 r"Model & $E_{80\%}$ (kJ) & $E_{85\%}$ (kJ) & $E_{90\%}$ (kJ) & $T_{90\%}$ (s) \\", r"\midrule"]
        for m in ORDER:
            if m not in agg.index:
                continue
            r = agg.loc[m]
            lines.append(f"{m} & {fmt(r.energy_80_j / 1000)} & {fmt(r.energy_85_j / 1000)} & "
                         f"{fmt(r.energy_90_j / 1000)} & {fmt(r.time_90_s, '{:.0f}')} \\\\")
            s = SHORT[m]
            for k in (80, 85, 90):
                cmd(f"etoa{['zero','one','two'][(k - 80) // 5]}{s}", fmt(r[f"energy_{k}_j"] / 1000))
                cmd(f"epochtoa{['zero','one','two'][(k - 80) // 5]}{s}", fmt(r[f"epoch_{k}"], "{:.1f}"))
            cmd(f"ttoatwo{s}", fmt(r.time_90_s, "{:.0f}"))
            cmd(f"curveacc{s}", f"{r.final_acc * 100:.2f}")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "tab_ext_energy_to_acc.tex"), "w").write("\n".join(lines))

    if cpu is not None:
        fig_cpu(cpu)
        lines = [r"\begin{tabular}{llcccc}", r"\toprule",
                 r"Model & Runtime & Acc.\ (\%) & ms/img & Lat.\ (ms) & Size (MB) \\", r"\midrule"]
        for m in ORDER:
            d = cpu[cpu.model == m].set_index("variant")
            if d.empty:
                continue
            for i, v in enumerate(VARIANTS):
                r = d.loc[v]
                short = {"PyTorch FP32": "PyTorch FP32", "ONNX Runtime FP32": "ORT FP32",
                         "ONNX Runtime INT8": "ORT INT8"}[v]
                lines.append(f"{m if i == 0 else ''} & {short} & {r.accuracy * 100:.2f} & "
                             f"{r.ms_per_img_batch:.3f} & {r.latency_b1_ms:.2f} & {r.model_size_mb:.1f} \\\\")
            lines.append(r"\addlinespace[2pt]")
            s = SHORT[m]
            pt, of, q = d.loc[VARIANTS[0]], d.loc[VARIANTS[1]], d.loc[VARIANTS[2]]
            cmd(f"ortspeed{s}", f"{pt.ms_per_img_batch / of.ms_per_img_batch:.1f}")
            cmd(f"intspeed{s}", f"{pt.ms_per_img_batch / q.ms_per_img_batch:.1f}")
            cmd(f"intdrop{s}", f"{(of.accuracy - q.accuracy) * 100:.2f}")
            cmd(f"intsize{s}", f"{of.model_size_mb / q.model_size_mb:.1f}")
            cmd(f"intms{s}", f"{q.ms_per_img_batch:.3f}")
            cmd(f"ptms{s}", f"{pt.ms_per_img_batch:.3f}")
            cmd(f"intlat{s}", f"{q.latency_b1_ms:.2f}")
        lines[-1] = r"\bottomrule"
        lines.append(r"\end{tabular}")
        open(os.path.join(TAB, "tab_ext_cpu.tex"), "w").write("\n".join(lines))

    open(os.path.join(PAPER, "numbers_ext.tex"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
