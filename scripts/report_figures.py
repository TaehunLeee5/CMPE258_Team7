"""Report figures built from committed result artifacts.

    python scripts/report_figures.py --only key_metrics method_bars per_run_strip \
        --groups hard_uniform_warm0 hard_fgas_warm0          # main result -> results/final/figures/
    python scripts/report_figures.py --only trade_off ablations --hard-dir results/final/variants \
        --out-dir results/final/variants/figures

Main results (from --hard-dir, default results/final/warm0; skipped if missing):
  key_metrics          worst-case, crop full-message, mean and full-message accuracy per method
                       (main_comparison.csv from scripts/aggregate_seeds.py); --groups restricts the methods
  method_bars          bit accuracy per attack, mean +- std over seeds (main_comparison.csv)
  per_run_strip        bit accuracy of every run per attack, one dot per seed, median per method
                       (per_run.csv from scripts/aggregate_seeds.py --no-group)
  fgas_over_time       FGAS sampling probabilities over training (runs/hard_fgas_warm0_s42/fgas_history.json,
                       or runs/hard_fgas_s42)
  trade_off            worst-case and mean attacked accuracy vs test PSNR across image-loss
                       weights 100 / 200 / 400, one line per method; weight 200 = runs/hard_<m>_s*
                       (mean +- std over seeds), 100 / 400 = <variants-dir>/runs/hard_<m>_w<w>_s*
  ablations            worst-case and mean accuracy per FGAS variant (<variants-dir>/runs/
                       hard_fgas_<variant>_s42), reference lines for uniform and FGAS at seed 42
  new_attack_examples  JPEG, crop, occlusion, real JPEG and combo on a watermarked crop
                       (runs/<run>/best.pt and the prepared DIV2K test images)
  pipeline             architecture diagram of the final setup (7 attacks, image-loss weight 0 -> 200)

Early DIV2K baseline (development history, from results/archive/div2k_baseline):
  architecture     pipeline diagram of the early 4-attack setup
  robustness       per-attack bit / full-message accuracy (baseline_eval.json)
  training_curves  accuracy, PSNR and image-loss weight per epoch (baseline_uniform/metrics.csv)
  fgas_probs       uniform vs FGAS sampling probabilities (fgas_update.csv)
  attack_examples  one validation crop: cover, watermarked, and each attack
                   (needs baseline_uniform/best.pt and the prepared DIV2K cache)
"""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
BASELINE = RESULTS / "archive" / "div2k_baseline"  # early DIV2K baseline
ATTACKS = ["noise", "blur", "brightness", "resize"]
# Categorical slots 1-3 of a palette validated for colour-blind separation (all pairs), plus chart chrome.
COLORS = {"uniform": "#2a78d6", "fgas": "#eb6834", "static": "#1baf7a",
          "bit": "#2a78d6", "msg": "#eb6834", "psnr": "#1baf7a"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
       "surface": "#ffffff"}
plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans",
    "figure.facecolor": INK["surface"], "axes.facecolor": INK["surface"], "savefig.facecolor": INK["surface"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK["axis"], "axes.linewidth": 0.8,
    "axes.labelcolor": INK["secondary"], "axes.titlecolor": INK["primary"], "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": INK["muted"], "ytick.color": INK["muted"], "xtick.labelcolor": INK["secondary"],
    "ytick.labelcolor": INK["secondary"], "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": INK["grid"], "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK["secondary"],
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "text.color": INK["primary"],
})
BAR = {"edgecolor": INK["surface"], "linewidth": 1.5}  # surface gap between touching bars


def _save(fig, out_dir, name):
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path}")


def architecture(out_dir):
    _diagram(out_dir, "architecture", "DIV2K crop\n3 × 128 × 128",
             "one attack per batch, a ~ p(a)\nGaussian noise σ = 0.1\nGaussian blur 9×9, σ = 2\n"
             "brightness × U[0.3, 1.7]\nresize ×0.25 and back",
             "20 · MSE(I_w, I)\n+ BCE(logits, m)\n\nimage weight\nwarm-up 1 → 20",
             "Baseline:  p(a) = 1/4 for every attack\nProposed: p(a) re-estimated by FGAS")


def pipeline(out_dir):
    """The architecture diagram for the hardened benchmark (7 attacks, image-loss weight 0 -> 200)."""
    _diagram(out_dir, "pipeline", "COCO crop (train)\nDIV2K crop (test)\n3 × 128 × 128",
             "one attack per batch, a ~ p(a)\nnoise · blur · brightness\nresize · JPEG (differentiable)\n"
             "crop 50–80% · occlusion 10–25%\n\ntest only: real JPEG Q50,\nresize 0.5 + real JPEG",
             "λ · MSE(I_w, I)\n+ BCE(logits, m)\n\nλ = 0 until the\nmessage is learned,\nthen ramp → 200",
             "Uniform: p(a) = 1/7 for every attack\nFGAS:    p(a) from validation failures,\n"
             "         updated every 2 epochs")


def _diagram(out_dir, name, cover_body, attack_body, loss_body, legend):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(-1, 124)
    ax.set_ylim(-1, 45)
    ax.axis("off")

    def box(x, y, w, h, title, body="", color="#e8f0fb", edge="#2b6cb0", size=8.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=color, edgecolor=edge, linewidth=1.4))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=10, fontweight="bold")
        if body:
            ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=size, linespacing=1.4)

    def arrow(x1, y1, x2, y2, text="", color="#333333", ls="-", rad=0.0, tx=0.0, ty=1.2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=color,
                                     linewidth=1.4, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, ha="center", fontsize=8, color=color)

    box(0, 31, 16, 11, "Cover image", cover_body, "#f4f4f4", "#666666", size=7.4)
    box(0, 16, 16, 11, "Message m", "32 random bits", "#f4f4f4", "#666666")
    box(22, 16, 27, 26, "Encoder",
        "4 × Conv-BN-ReLU on cover\n+ learned message map\n(Linear 32 → 8×16×16,\n"
        "block-upsampled to 128×128)\n→ fuse conv → 1×1 residual r\nI_w = clamp(I + r, 0, 1)", size=7.8)
    box(55, 16, 23, 26, "Distortion layer", attack_body, "#fdf1e3", "#dd8a2c", size=7.6)
    box(84, 16, 18, 26, "Decoder", "7 × Conv-BN-ReLU\n(3 stride-2 stages)\n→ 4×4 avg-pool\n→ Linear\n→ 32 logits",
        size=7.8)
    box(108, 20, 15, 22, "Loss", loss_body, "#eef7ee", "#2f855a", size=7.8)

    arrow(16, 36.5, 22, 33)
    arrow(16, 21.5, 22, 25)
    arrow(49, 29, 55, 29, "I_w")
    arrow(78, 29, 84, 29, "a(I_w)")
    arrow(102, 33, 108, 33)

    box(40, 0, 52, 10, "Failure-Guided Attack Sampling (FGAS)",
        "every k epochs: validation bit acc per attack → failure_a = 1 − acc_a\n"
        "p(a) = floor + (1 − K·floor) · failure_a / Σ failure", "#fbeaea", "#c0392b", size=7.8)
    arrow(93, 16, 92.5, 6, "attack-wise\nvalidation", color="#c0392b", ls="--", rad=-0.35, tx=9, ty=-1)
    arrow(66.5, 10.4, 66.5, 16, "updated p(a)", color="#c0392b", ls="--", tx=7, ty=-1.2)
    ax.text(0, 6, legend, fontsize=8.5, va="center", color="#444444", family="monospace")
    _save(fig, out_dir, name)


def robustness(out_dir):
    ev = json.loads((BASELINE / "baseline_eval.json").read_text())
    names = ["clean"] + ATTACKS
    bit = [100 * ev["attacks"][n]["bit_acc"] for n in names]
    msg = [100 * ev["attacks"][n]["msg_acc"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = range(len(names))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], bit, w, label="Bit accuracy", color=COLORS["bit"])
    b2 = ax.bar([i + w / 2 for i in x], msg, w, label="Full-message accuracy (all 32 bits)", color=COLORS["msg"])
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, f"{bar.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(list(x), [n.capitalize() for n in names])
    ax.set_ylim(95, 100.6)
    ax.set_ylabel("Accuracy (%)  [axis starts at 95%]")
    q = ev["image_quality"]
    ax.set_title(f"Uniform baseline, epoch {ev['epoch']}, {ev['num_samples']} validation crops "
                 f"(PSNR {q['psnr']:.2f} dB, SSIM {q['ssim']:.3f})", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    _save(fig, out_dir, "robustness")


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def training_curves(out_dir):
    rows = _read_csv(BASELINE / "baseline_uniform" / "metrics.csv")
    ep = [int(r["epoch"]) for r in rows]
    best = json.loads((BASELINE / "baseline_eval.json").read_text())["epoch"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    a1.plot(ep, [100 * float(r["train_bit_acc"]) for r in rows], label="Train (sampled attack)", color="#718096")
    a1.plot(ep, [100 * float(r["val_mean_attacked_bit_acc"]) for r in rows], label="Val, mean over 4 attacks",
            color=COLORS["bit"])
    a1.plot(ep, [100 * float(r["val_worst_bit_acc"]) for r in rows], label="Val, worst attack", color=COLORS["fgas"])
    a1.set_ylim(45, 101)
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Bit accuracy (%)")
    a1.set_title("Message recovery")
    a1.legend(fontsize=8, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.7))
    inset = a1.inset_axes([0.36, 0.1, 0.6, 0.36])
    tail = [i for i, e in enumerate(ep) if e >= 5]
    inset.plot([ep[i] for i in tail], [100 * float(rows[i]["val_mean_attacked_bit_acc"]) for i in tail],
               color=COLORS["bit"], lw=1)
    inset.plot([ep[i] for i in tail], [100 * float(rows[i]["val_worst_bit_acc"]) for i in tail],
               color=COLORS["fgas"], lw=1)
    inset.set_ylim(98.8, 100.05)
    inset.tick_params(labelsize=7)
    inset.set_title("epochs 5-60 (zoom)", fontsize=7)

    a2.plot(ep, [float(r["val_psnr"]) for r in rows], color=COLORS["psnr"], label="Val PSNR")
    a2.axvline(best, color="#888888", ls=":", lw=1)
    a2.text(best - 1, 18.5, f"best.pt\n(epoch {best})", ha="right", fontsize=8, color="#555555")
    a2.set_xlabel("Epoch")
    a2.set_ylabel("PSNR (dB)", color=COLORS["psnr"])
    a2.set_title("Imperceptibility vs. image-loss weight")
    tw = a2.twinx()
    tw.plot(ep, [float(r["image_loss_weight"]) for r in rows], color="#999999", ls="--", lw=1.2)
    tw.set_ylabel("image-loss weight (dashed)", color="#777777")
    tw.spines["top"].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "training_curves")


def fgas_probs(out_dir):
    rows = _read_csv(BASELINE / "fgas_update.csv")
    names = [r["attack"] for r in rows]
    old = [100 * float(r["old_prob"]) for r in rows]
    new = [100 * float(r["new_prob"]) for r in rows]
    fail = [100 * float(r["failure"]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    a1.bar(names, fail, color="#c9a227")
    for i, v in enumerate(fail):
        a1.text(i, v + 0.004, f"{v:.2f}%", ha="center", fontsize=8)
    a1.set_ylabel("Failure = 1 - bit acc (%)")
    a1.set_title("Step 1: validation failure per attack")
    x = range(len(names))
    w = 0.38
    a2.bar([i - w / 2 for i in x], old, w, label="Uniform (baseline)", color=COLORS["uniform"])
    b = a2.bar([i + w / 2 for i in x], new, w, label="FGAS update", color=COLORS["fgas"])
    for bar in b:
        a2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6, f"{bar.get_height():.0f}%",
                ha="center", fontsize=8)
    a2.axhline(10, color="#555555", ls=":", lw=1)
    a2.text(-0.55, 10.8, "10% floor", ha="left", fontsize=7.5, color="#555555")
    a2.set_xticks(list(x), names)
    a2.set_ylabel("Sampling probability (%)")
    a2.set_title("Step 2: new attack sampling distribution")
    a2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    _save(fig, out_dir, "fgas_probs")


def attack_examples(out_dir, index=100):
    import torch

    from wm.attacks import build_attacks
    from wm.config import set_seed
    from wm.data import build_val_dataset
    from wm.metrics import psnr

    from wm.models import build_model

    ckpt = torch.load(BASELINE / "baseline_uniform" / "best.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    set_seed(cfg["experiment"]["seed"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ev = json.loads((BASELINE / "baseline_eval.json").read_text())
    attacks = build_attacks(ATTACKS, cfg["attacks"]["params"])
    cover = build_val_dataset(cfg)[index].unsqueeze(0)
    message = torch.randint(0, 2, (1, cfg["message"]["length"]), generator=torch.Generator().manual_seed(7)).float()
    labels = {"noise": "Gaussian noise s=0.1", "blur": "Blur 9x9, s=2", "brightness": "Brightness x[0.3,1.7]",
              "resize": "Resize x0.25 -> x4"}
    panels = []
    with torch.no_grad():
        wm = model.encoder(cover, message)
        panels.append((cover, "Original"))
        panels.append((wm, f"Watermarked\nPSNR {psnr(wm, cover):.1f} dB"))
        for name in ATTACKS:
            attacked = attacks[name](wm)
            correct = int(((model.decoder(attacked) > 0).float() == message).sum())
            panels.append((attacked, f"{labels[name]}\n{correct}/32 bits here | "
                                     f"val {100 * ev['attacks'][name]['bit_acc']:.2f}%"))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.9))
    for axis, (img, title) in zip(axes, panels):
        axis.imshow(img[0].permute(1, 2, 0).clamp(0, 1).numpy())
        axis.set_title(title, fontsize=7.8)
        axis.axis("off")
    fig.tight_layout()
    _save(fig, out_dir, "attack_examples")


HARD_DIR = RESULTS / "final" / "warm0"
VARIANTS_DIR = RESULTS / "final" / "variants"
WEIGHTS = (100, 200, 400)
ABLATIONS = {"floor002": "floor 0.02", "floor010": "floor 0.10", "int1": "update every epoch",
             "int5": "update every 5 epochs", "p2": "power 2", "lossweight": "loss weighting"}
METHODS = {"hard_uniform": ("Uniform", COLORS["uniform"]), "hard_fgas": ("FGAS", COLORS["fgas"]),
           # fixed warm-up (image-loss weight 0 until the message is learned)
           "hard_uniform_warm0": ("Uniform", COLORS["uniform"]),
           "hard_static_warm0": ("Static mix", COLORS["static"]),
           "hard_fgas_warm0": ("FGAS", COLORS["fgas"])}
FGAS_RUNS = ("hard_fgas_s42", "hard_fgas_warm0_s42")
GROUPS = None  # --groups: restrict method_bars / per_run_strip / key_metrics to these run groups  # fgas_over_time: first one present in --hard-dir
HARD_ATTACKS = ["clean", "noise", "blur", "brightness", "resize", "jpeg", "crop", "occlusion", "jpeg_real", "combo"]


def _missing(*paths):
    gone = [p for p in paths if not Path(p).exists()]
    for p in gone:
        print(f"skipped: {p} not found")
    return bool(gone)


def method_bars(out_dir):
    path = HARD_DIR / "main_comparison.csv"
    if _missing(path):
        return
    stats = {(r["group"], r["metric"]): r for r in _read_csv(path)}
    methods = [m for m in METHODS if (m, "clean_bit_acc") in stats and (GROUPS is None or m in GROUPS)]
    names = [a for a in HARD_ATTACKS if all((m, f"{a}_bit_acc") in stats for m in methods)]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.8 / max(len(methods), 1)
    for k, method in enumerate(methods):
        label, color = METHODS[method]
        rows = [stats[(method, f"{a}_bit_acc")] for a in names]
        x = [i + (k - (len(methods) - 1) / 2) * w for i in range(len(names))]
        psnr = stats[(method, "psnr")]
        n = int(rows[0]["n"])
        spread = f" ± {float(psnr['std']):.2f}" if n > 1 else ""  # no spread to show for a single seed
        ax.bar(x, [100 * float(r["mean"]) for r in rows], w, **BAR,
               yerr=[100 * float(r["std"]) for r in rows] if n > 1 else None, capsize=2,
               error_kw={"elinewidth": 1, "ecolor": INK["secondary"]}, color=color,
               label=f"{label} (n={n} seed{'s' if n > 1 else ''}, PSNR {float(psnr['mean']):.2f}{spread} dB)")
    ax.set_xticks(range(len(names)), names)
    ax.axvline(len([a for a in names if a not in ("jpeg_real", "combo")]) - 0.5, color=INK["axis"], ls=":", lw=1)
    ax.text(len(names) - 1, 101.5, "test-only attacks", ha="center", fontsize=8, color=INK["muted"])
    ax.set_ylabel("Bit accuracy (%)")
    ax.set_ylim(50, 103)
    title = " vs ".join(METHODS[m][0] for m in methods)
    ax.set_title(f"Bit accuracy per attack: {title} (DIV2K test set)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(methods))
    _save(fig, out_dir, "method_bars")


KEY_METRICS = [("worst_bit_acc", "Hardest attack (crop)\nbit accuracy"),
               ("crop_msg_acc", "Crop: whole message\ncorrect"),
               ("mean_attacked_bit_acc", "Average bit accuracy\n(7 training attacks)"),
               ("mean_attacked_msg_acc", "Whole message correct\n(average)")]


def key_metrics(out_dir):
    """Headline metrics per method, mean +- std over seeds, with PSNR in the legend."""
    path = HARD_DIR / "main_comparison.csv"
    if _missing(path):
        return
    stats = {(r["group"], r["metric"]): r for r in _read_csv(path)}
    methods = [m for m in METHODS if (m, "worst_bit_acc") in stats and (GROUPS is None or m in GROUPS)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / max(len(methods), 1)
    for k, method in enumerate(methods):
        label, color = METHODS[method]
        rows = [stats[(method, metric)] for metric, _ in KEY_METRICS]
        x = [i + (k - (len(methods) - 1) / 2) * w for i in range(len(KEY_METRICS))]
        means = [100 * float(r["mean"]) for r in rows]
        bars = ax.bar(x, means, w, **BAR, yerr=[100 * float(r["std"]) for r in rows], capsize=2,
                      error_kw={"elinewidth": 1, "ecolor": INK["secondary"]}, color=color,
                      label=f"{label} (n={rows[0]['n']} seeds, PSNR {float(stats[(method, 'psnr')]['mean']):.1f} dB)")
        ax.bar_label(bars, labels=[f"{m + 1e-9:.1f}" for m in means], padding=4, fontsize=9,
                     color=INK["primary"], fontweight="bold")
    ax.set_xticks(range(len(KEY_METRICS)), [name for _, name in KEY_METRICS], fontsize=9)
    ax.set_ylabel("Percent of test images / bits")
    ax.set_ylim(0, 110)
    ax.set_title("Uniform vs FGAS on unseen DIV2K images (mean ± std over 5 seeds)")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(methods))
    _save(fig, out_dir, "key_metrics")


SEED_SUFFIX = re.compile(r"_s(\d+)$")  # same rule as scripts/aggregate_seeds.py
FALLBACK_COLORS = ["#2b6cb0", "#dd8a2c", "#2f855a", "#805ad5", "#b7791f", "#319795"]


def per_run_strip(out_dir):
    """Bit accuracy of every run per attack, one dot per seed, grouped by run name minus `_sNN`."""
    path = HARD_DIR / "per_run.csv"
    if _missing(path):
        return
    rows = _read_csv(path)
    groups = {}
    for row in rows:
        group = SEED_SUFFIX.sub("", row["run"])
        if GROUPS is None or group in GROUPS:
            groups.setdefault(group, []).append(row)
    rank = ("uniform", "static", "fgas")  # baselines first, FGAS last; anything else after
    groups = dict(sorted(groups.items(), key=lambda kv: next(
        (i for i, word in enumerate(rank) if word in kv[0]), len(rank))))
    names = [a for a in HARD_ATTACKS if f"{a}_bit_acc" in rows[0]]
    fallback = iter(FALLBACK_COLORS * 2)
    style = {g: METHODS.get(g, (g, None)) for g in groups}
    style = {g: (label, color or next(fallback)) for g, (label, color) in style.items()}
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.7 / max(len(groups), 1)
    for k, (group, members) in enumerate(groups.items()):
        label, color = style[group]
        offset = (k - (len(groups) - 1) / 2) * w
        for i, attack in enumerate(names):
            values = [100 * float(r[f"{attack}_bit_acc"]) for r in members]
            jitter = [(j - (len(values) - 1) / 2) * w / max(len(values), 2) * 0.8 for j in range(len(values))]
            ax.scatter([i + offset + d for d in jitter], values, s=26, color=color, alpha=0.9,
                       edgecolors=INK["surface"], linewidths=1,
                       label=f"{label} (n={len(members)})" if i == 0 else None, zorder=3)
            ax.hlines(statistics.median(values), i + offset - w / 2, i + offset + w / 2, color=color, lw=2,
                      zorder=4)
    ax.axhline(50, color=INK["muted"], ls="--", lw=1)
    ax.text(-0.45, 49.5, "chance", ha="left", va="top", fontsize=8, color=INK["muted"])
    ax.axvline(len([a for a in names if a not in ("jpeg_real", "combo")]) - 0.5, color=INK["axis"], ls=":", lw=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(45, 101)
    ax.set_ylabel("Bit accuracy (%)")
    ax.set_title("Every run on the DIV2K test set (one dot per seed, line = median)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(groups))
    _save(fig, out_dir, "per_run_strip")


def fgas_over_time(out_dir, run=None):
    run = run or next((r for r in FGAS_RUNS if (HARD_DIR / "runs" / r).exists()), FGAS_RUNS[0])
    path = HARD_DIR / "runs" / run / "fgas_history.json"
    if _missing(path):
        return
    history = json.loads(path.read_text())
    names = [r["attack"] for r in history[0]["rows"]]
    # Distribution in force from each update until the next one (the first segment is the initial one).
    starts = [0] + [h["step"] for h in history]
    ends = starts[1:] + [starts[-1] + (starts[-1] - starts[-2] if len(starts) > 1 else 1)]
    probs = [[100 * history[0]["rows"][i]["old_prob"]] + [100 * h["rows"][i]["new_prob"] for h in history]
             for i in range(len(names))]
    widths = [e - s for s, e in zip(starts, ends)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bottom = [0.0] * len(starts)
    for name, values, color in zip(names, probs, plt.get_cmap("tab10").colors):
        ax.bar(starts, values, widths, bottom=bottom, align="edge", color=color, label=name, linewidth=0)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_xlim(starts[0], ends[-1])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Epoch (FGAS update after this epoch)")
    ax.set_ylabel("Sampling probability (%)")
    ax.set_title(f"FGAS attack distribution over training ({run})", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    _save(fig, out_dir, "fgas_over_time")


def _load_eval(run_dir):
    """Test-set PSNR, worst-case and mean attacked bit accuracy of one run (None if not finished)."""
    path = Path(run_dir) / "best_test_eval.json"
    if not path.exists():
        return None
    ev = json.loads(path.read_text())
    return {"psnr": ev["image_quality"]["psnr"], "worst": ev["worst_case"]["bit_acc"],
            "mean": ev["mean_attacked_bit_acc"]}


def _runs(base, pattern):
    return [e for e in (_load_eval(p) for p in sorted((Path(base) / "runs").glob(pattern))) if e]


def _mean_std(values):
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def trade_off(out_dir):
    """Accuracy vs PSNR across image-loss weights 100 / 200 / 400, one line per method.

    Weight 200 is the main comparison (all seeds in --hard-dir, mean +- std);
    weights 100 and 400 come from --variants-dir. Missing runs are skipped.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    plotted = False
    for method, (label, color) in METHODS.items():
        points = []
        for weight in WEIGHTS:
            runs = (_runs(HARD_DIR, f"{method}_s*") if weight == 200
                    else _runs(VARIANTS_DIR, f"{method}_w{weight}_s*"))
            if runs:
                stats = {k: _mean_std([r[k] for r in runs]) for k in ("psnr", "worst", "mean")}
                points.append((weight, len(runs), stats))
        if not points:
            continue
        plotted = True
        points.sort(key=lambda p: p[2]["psnr"][0])
        seeds = ", ".join(f"w{w}: n={n}" for w, n, _ in sorted(points))
        legend = label if all(n == 1 for _, n, _ in points) else f"{label} ({seeds})"
        for ax, key in zip(axes, ("worst", "mean")):
            ax.errorbar([p[2]["psnr"][0] for p in points], [100 * p[2][key][0] for p in points],
                        xerr=[p[2]["psnr"][1] for p in points], yerr=[100 * p[2][key][1] for p in points],
                        color=color, marker="o", ms=7, mec=INK["surface"], mew=1.5, capsize=2,
                        label=legend)
            for weight, _, stats in points:
                ax.annotate(f"w{weight}", (stats["psnr"][0], 100 * stats[key][0]), fontsize=7.5,
                            xytext=(6, -12 if method == "hard_uniform" else 6), textcoords="offset points",
                            color=INK["secondary"])
    if not plotted:
        plt.close(fig)
        print(f"skipped: no trade-off runs in {HARD_DIR / 'runs'} or {VARIANTS_DIR / 'runs'}")
        return
    for ax, title in zip(axes, ("Hardest attack", "Average over attacks")):
        ax.margins(x=0.1, y=0.15)  # room for the point labels
        ax.set_xlabel("Test PSNR (dB)")
        ax.set_ylabel("Bit accuracy (%)")
        ax.set_title(f"{title} vs image quality")
        ax.legend(fontsize=8)
    fig.text(0.5, -0.02, "Point labels = image-loss weight (higher = less visible watermark). Single seed (42).",
             ha="center", fontsize=8, color=INK["muted"])
    fig.tight_layout()
    _save(fig, out_dir, "trade_off")


def ablations(out_dir):
    """Worst-case and mean bit accuracy per FGAS variant (seed 42), with uniform and default FGAS as references."""
    refs = {m: _load_eval(HARD_DIR / "runs" / f"{m}_s42") for m in METHODS}
    variants = {v: _load_eval(VARIANTS_DIR / "runs" / f"hard_fgas_{v}_s42") for v in ABLATIONS}
    if not any(variants.values()):
        print(f"skipped: no hard_fgas_<variant>_s42 runs in {VARIANTS_DIR / 'runs'}")
        return
    names = [v for v in ABLATIONS if variants[v]]  # variants without a finished run are left out
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, title in zip(axes, ("worst", "mean"), ("Hardest attack", "Average over training attacks")):
        values = [100 * variants[v][key] if variants[v] else None for v in names]
        known = [v for v in values if v is not None]
        for method, ls, color in (("hard_uniform", "--", COLORS["uniform"]), ("hard_fgas", ":", INK["primary"])):
            if refs[method]:
                label = "Uniform" if method == "hard_uniform" else "FGAS, default settings"
                ax.axhline(100 * refs[method][key], color=color, ls=ls, lw=1.6, label=label)
                known.append(100 * refs[method][key])
        low, high = min(known), max(known)
        bottom, top = max(0.0, low - 0.25 * (high - low + 1)), min(100.5, high + 0.25 * (high - low + 1))
        ax.set_ylim(bottom, top)
        bars = ax.bar(range(len(names)), values, 0.6, color=COLORS["fgas"], **BAR)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], label_type="center", fontsize=9,
                     color=INK["surface"], fontweight="bold")
        ax.set_xticks(range(len(names)), [ABLATIONS[v] for v in names], rotation=20, ha="right")
        ax.set_ylabel("Bit accuracy (%)")
        ax.set_title(title, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2)
    fig.suptitle("FGAS settings: every variant beats uniform on the hardest attack (seed 42, exploratory)",
                 fontsize=11, fontweight="bold", x=0.01, ha="left", color=INK["primary"])
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, out_dir, "ablations")


def new_attack_examples(out_dir, run="hard_fgas_warm0_s42", index=10):
    import torch

    from wm.attacks import build_attacks
    from wm.config import set_seed
    from wm.data import build_test_loader
    from wm.metrics import psnr
    from wm.models import build_model

    path = HARD_DIR / "runs" / run / "best.pt"
    if _missing(path):
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    set_seed(cfg["experiment"]["seed"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    names = ["jpeg", "crop", "occlusion", "jpeg_real", "combo"]
    params = dict(cfg["attacks"]["params"])
    params.update(jpeg={"quality": 50}, crop={"keep": 0.6}, occlusion={"area": 0.35, "fill": 0.5})
    attacks = build_attacks(names, params)
    labels = {"jpeg": "Diff. JPEG Q50", "crop": "Crop 60% area", "occlusion": "Occlusion 35%",
              "jpeg_real": f"Real JPEG Q{params['jpeg_real']['quality']}", "combo": "Resize 0.5 + real JPEG"}
    cover = build_test_loader(cfg).dataset[index].unsqueeze(0)  # held-out DIV2K crop
    message = torch.randint(0, 2, (1, cfg["message"]["length"]), generator=torch.Generator().manual_seed(7)).float()
    with torch.no_grad():
        wm = model.encoder(cover, message)
        residual = (wm - cover).abs()
        panels = [(cover, "Original"), (wm, f"Watermarked\nPSNR {psnr(wm, cover):.1f} dB"),
                  (residual / residual.max().clamp(min=1e-8), "|residual| (normalized)")]
        for name in names:
            torch.manual_seed(3)
            attacked = attacks[name](wm)
            correct = int(((model.decoder(attacked) > 0).float() == message).sum())
            panels.append((attacked, f"{labels[name]}\n{correct}/32 bits"))
    fig, axes = plt.subplots(1, len(panels), figsize=(2.1 * len(panels), 2.7))
    for axis, (img, title) in zip(axes, panels):
        axis.imshow(img[0].permute(1, 2, 0).clamp(0, 1).numpy())
        axis.set_title(title, fontsize=7.8)
        axis.axis("off")
    fig.tight_layout()
    _save(fig, out_dir, "new_attack_examples")


FIGURES = {"architecture": architecture, "pipeline": pipeline, "robustness": robustness, "training_curves": training_curves,
           "fgas_probs": fgas_probs, "attack_examples": attack_examples, "method_bars": method_bars,
           "per_run_strip": per_run_strip, "key_metrics": key_metrics,
           "fgas_over_time": fgas_over_time, "trade_off": trade_off,
           "ablations": ablations, "new_attack_examples": new_attack_examples}


def main():
    global HARD_DIR, VARIANTS_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=sorted(FIGURES))
    parser.add_argument("--out-dir", default=str(RESULTS / "final" / "figures"))
    parser.add_argument("--hard-dir", default=str(HARD_DIR), help="collected hardened-benchmark results")
    parser.add_argument("--variants-dir", default=str(VARIANTS_DIR),
                        help="image-weight and FGAS-variant runs (trade_off, ablations)")
    parser.add_argument("--groups", nargs="*", default=None,
                        help="only these run groups in method_bars, per_run_strip and key_metrics")
    args = parser.parse_args()
    HARD_DIR, VARIANTS_DIR = Path(args.hard_dir), Path(args.variants_dir)
    global GROUPS
    GROUPS = set(args.groups) if args.groups else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        FIGURES[name](out_dir)


if __name__ == "__main__":
    main()
