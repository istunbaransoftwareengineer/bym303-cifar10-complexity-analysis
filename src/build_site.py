"""
Builds the data file of the interactive results site (site/data.js) from results/.

    python src/build_site.py          # then open site/index.html (or serve the site/ folder)

The site itself (site/index.html, site/app.js, site/style.css) is static; GitHub Actions
runs this script and publishes the site/ folder to GitHub Pages on every push to main.
"""
import json
import math
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "site", "data.js")
ORDER = ["MLP", "SmallCNN", "MediumCNN", "MobileNetV2", "ResNet18"]

# metrics of the main study shown on the site: key -> (column stem in summary_by_model_fraction.csv, scale)
MAIN_METRICS = {
    "accuracy": ("accuracy", 100),
    "f1": ("f1_macro", 100),
    "roc_auc": ("roc_auc_macro", 100),
    "train_time_s": ("train_time_s", 1),
    "train_gpu_energy_kj": ("train_gpu_energy_kj", 1),
    "train_total_energy_kj": ("train_total_energy_kj", 1),
    "co2_g": ("train_cc_emissions_g", 1),
    "gpu_power_w": ("train_gpu_power_avg_w", 1),
    "vram_mb": ("train_peak_vram_torch_mb", 1),
    "ram_mb": ("train_peak_ram_mb", 1),
    "tflops": ("achieved_tflops", 1),
    "infer_ms_per_img": ("infer_time_s", 1000 / 10000),  # one pass over the 10k test set -> ms per image
    "infer_mj_per_img": ("infer_energy_mj_per_img", 1),
    "latency_ms": ("latency_b1_ms", 1),
    "cpu_ms_per_img": ("cpu_infer_ms_per_img", 1),
}


def clean(v, digits=4):
    """Round floats for a compact file; NaN -> None (JSON null)."""
    if isinstance(v, float):
        return None if math.isnan(v) else float(f"{v:.{digits}g}")
    return v


def records(df):
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def build(out=OUT):
    comp = pd.read_csv(os.path.join(RES, "model_complexity.csv")).set_index("model")
    summ = pd.read_csv(os.path.join(RES, "summary_by_model_fraction.csv"))
    with open(os.path.join(RES, "system_info.json")) as f:
        info = json.load(f)
    raw = pd.read_csv(os.path.join(RES, "raw_runs.csv"))

    models = [{"name": m, "params": int(comp.loc[m, "params"]), "macs": float(comp.loc[m, "macs_per_sample"]),
               "activations": float(comp.loc[m, "activations_per_sample"]),
               "layers": int(comp.loc[m, "weight_layers"])} for m in ORDER]

    main = []
    for _, r in summ.iterrows():
        row = {"model": r["model"], "fraction": r["fraction"], "n": int(round(r["n_train_mean"])),
               "runs": int(r["n_runs"])}
        for key, (stem, scale) in MAIN_METRICS.items():
            if f"{stem}_mean" in r:
                row[key] = clean(r[f"{stem}_mean"] * scale)
                row[key + "_sd"] = clean(r[f"{stem}_std"] * scale)
        main.append(row)

    fits = read("scaling_exponents.csv")
    exp_cols = ["model", "metric", "exponent_b", "ci95_low", "ci95_high", "r2"]
    exponents = records(fits[exp_cols]) if fits is not None else []

    data = {
        "generated_from": "results/ (raw_runs.csv and ext_*.csv)",
        "meta": {
            "runs": int(len(raw)),
            "train_hours": clean(raw["train_time_s"].sum() / 3600),
            "total_energy_wh": clean(raw["train_cc_total_energy_j"].sum() / 3600),
            "total_co2_g": clean(raw["train_cc_emissions_g"].sum()),
            "gpu": info.get("gpu_name"), "cpu": info.get("cpu"), "ram_gb": info.get("ram_total_gb"),
            "os": info.get("os"), "python": info.get("python"), "torch": info.get("torch"), "cuda": info.get("cuda"),
            "codecarbon": info.get("codecarbon"), "idle_power_w": clean(info.get("gpu_idle_power_w")),
        },
        "models": models,
        "main": main,
        "exponents": exponents,
    }

    sweep = read("ext_batch_sweep.csv")
    if sweep is not None:
        g = sweep.groupby(["model", "batch_size"])
        cols = ["peak_vram_torch_mb", "throughput_img_s", "gpu_energy_per_epoch_j", "time_per_epoch_s"]
        agg = g[cols].mean().join(g[cols].std().add_suffix("_sd")).reset_index()
        data["batch"] = records(agg)
    fit = read("ext_batch_memory_fit.csv")
    if fit is not None:
        data["batch_fit"] = records(fit[["model", "slope_mb_per_img", "theory_mb_per_img", "r2", "thr_gain"]])
    inf = read("ext_infer_batch_summary.csv")
    if inf is not None:
        data["infer_batch"] = records(inf[["model", "infer_batch", "ms_per_img", "throughput_img_s",
                                           "gpu_energy_mj_per_img", "peak_vram_torch_mb"]])
    curves = read("ext_accuracy_curves.csv")
    if curves is not None:
        g = curves.groupby(["model", "epoch"])
        agg = g[["cum_gpu_energy_j", "cum_train_time_s", "test_accuracy"]].mean()
        agg["test_accuracy_sd"] = g["test_accuracy"].std()
        agg = agg.reset_index()
        agg["cum_gpu_energy_kj"] = agg.pop("cum_gpu_energy_j") / 1000
        agg["test_accuracy"] *= 100
        agg["test_accuracy_sd"] *= 100
        data["curves"] = records(agg)
    eta = read("ext_energy_to_accuracy.csv")
    if eta is not None:
        keep = ["model", "final_acc", "energy_80_j", "energy_85_j", "energy_90_j", "time_90_s"]
        data["energy_to_accuracy"] = records(eta[keep])
    cpu = read("ext_cpu_deploy.csv")
    if cpu is not None:
        data["cpu"] = records(cpu[["model", "variant", "accuracy", "ms_per_img_batch", "latency_b1_ms",
                                   "model_size_mb"]])

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("// AUTO-GENERATED by src/build_site.py from results/ - do not edit by hand\n")
        f.write("window.STUDY = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
    return data


if __name__ == "__main__":
    d = build()
    sizes = {k: len(d.get(k, [])) for k in ("main", "batch", "curves", "cpu")}
    print(f"wrote {os.path.relpath(OUT, ROOT)}: " + ", ".join(f"{v} {k} rows" for k, v in sizes.items()))
