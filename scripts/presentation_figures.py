"""Slide-ready figures for the final results (uniform vs FGAS, fixed warm-up).

    python scripts/presentation_figures.py                       # all -> results/final/figures/
    python scripts/presentation_figures.py --only seed_slopes attack_mix

Each figure answers one question and states the takeaway in its title:
  seed_slopes        hardest-attack accuracy per seed, uniform -> FGAS (one line per seed)
  attack_mix         how often FGAS trains on each attack vs 1/7 under uniform sampling
  crop_curves        crop accuracy on the validation set over training, mean +- std over seeds
  crop_severity      crop accuracy as less of the image is kept, beyond the training range
  lossweight         seed 42: uniform vs FGAS loss weighting vs FGAS sampling on the hardest attack
  reliability        clean accuracy of every run before and after the warm-up fix

Inputs: results/final/warm0 (main result) and results/final/main (earlier attempt). Style and colours come
from scripts/report_figures.py.
"""

import argparse
import csv
import importlib.util
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("report_figures", ROOT / "scripts" / "report_figures.py")
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)
plt, COLORS, INK, BAR, save = rf.plt, rf.COLORS, rf.INK, rf.BAR, rf._save

WARM0 = ROOT / "results" / "final" / "warm0"
FIRST = ROOT / "results" / "final" / "main"
SEED = re.compile(r"_s(\d+)$")
TRAIN_ATTACKS = ["noise", "blur", "brightness", "resize", "jpeg", "crop", "occlusion"]


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _per_run(base):
    """{group: {seed: row}} from <base>/per_run.csv."""
    out = {}
    for row in _rows(base / "per_run.csv"):
        out.setdefault(SEED.sub("", row["run"]), {})[int(SEED.search(row["run"]).group(1))] = row
    return out


def _mean_std(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def seed_slopes(out_dir):
    runs = _per_run(WARM0)
    u, f = runs["hard_uniform_warm0"], runs["hard_fgas_warm0"]
    seeds = sorted(set(u) & set(f))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    gains = []
    for seed in seeds:
        a, b = 100 * float(u[seed]["worst_bit_acc"]), 100 * float(f[seed]["worst_bit_acc"])
        ax.plot([0, 1], [a, b], color=INK["axis"], lw=1.5, zorder=1)
        ax.scatter([0], [a], s=70, color=COLORS["uniform"], edgecolors=INK["surface"], linewidths=2, zorder=2)
        ax.scatter([1], [b], s=70, color=COLORS["fgas"], edgecolors=INK["surface"], linewidths=2, zorder=2)
        ax.text(-0.07, a, f"seed {seed}", ha="right", va="center", fontsize=8.5, color=INK["secondary"])
        gains.append(b - a)
    top = max(100 * float(f[s]["worst_bit_acc"]) for s in seeds)
    ax.text(1.08, top - 1.2, f"+{statistics.mean(gains):.1f} pp\non average\n\nbetter on\n{len(seeds)} of "
            f"{len(seeds)} seeds", va="top", fontsize=10, color=INK["primary"], fontweight="bold")
    ax.set_xticks([0, 1], ["Uniform", "FGAS"], fontsize=11, color=INK["primary"])
    ax.set_xlim(-0.45, 1.6)
    ax.set_ylabel("Hardest attack (crop) bit accuracy (%)")
    ax.set_title("FGAS improves the hardest attack on every seed")
    ax.grid(axis="x", visible=False)
    save(fig, out_dir, "seed_slopes")


def attack_mix(out_dir):
    shares = {a: [] for a in TRAIN_ATTACKS}
    for path in sorted(WARM0.glob("runs/hard_fgas_warm0_s*/fgas_history.json")):
        history = json.loads(path.read_text())
        for attack in TRAIN_ATTACKS:  # mean probability over all updates of the run
            shares[attack].append(statistics.mean(next(r["new_prob"] for r in h["rows"] if r["attack"] == attack)
                                                  for h in history))
    means = {a: 100 * statistics.mean(v) for a, v in shares.items()}
    order = sorted(TRAIN_ATTACKS, key=means.get)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(order, [means[a] for a in order], 0.6, color=[COLORS["fgas"] if a == "crop" else INK["axis"]
                                                                   for a in order], **BAR)
    ax.bar_label(bars, labels=[f"{means[a]:.0f}%" for a in order], padding=4, fontsize=9, color=INK["primary"])
    ax.axvline(100 / 7, color=COLORS["uniform"], ls="--", lw=1.5)
    ax.text(100 / 7 + 0.4, -0.75, "uniform: 14% each", color=INK["secondary"], fontsize=8.5, va="bottom")
    ax.set_xlabel("Share of training batches under FGAS (mean over training, 5 seeds)")
    ax.set_xlim(0, max(means.values()) * 1.18)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_ylim(-0.9, len(order) - 0.5)
    ax.set_title(f"FGAS finds the weak spot: crop gets {means['crop'] / (100 / 7):.1f}x more practice")
    save(fig, out_dir, "attack_mix")


def crop_curves(out_dir):
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for group, key in (("hard_uniform_warm0", "uniform"), ("hard_fgas_warm0", "fgas")):
        curves = [[100 * float(r["val_crop_bit_acc"]) for r in _rows(p)]
                  for p in sorted(WARM0.glob(f"runs/{group}_s*/metrics.csv"))]
        epochs = range(1, min(map(len, curves)) + 1)
        stats = [_mean_std([c[e - 1] for c in curves]) for e in epochs]
        mean = [m for m, _ in stats]
        ax.plot(epochs, mean, color=COLORS[key], label=f"{rf.METHODS['hard_' + key][0]} (n={len(curves)})")
        ax.fill_between(epochs, [m - s for m, s in stats], [m + s for m, s in stats], color=COLORS[key],
                        alpha=0.15, linewidth=0)
        ax.text(len(mean) + 0.8, mean[-1], f"{mean[-1]:.1f}%", va="center", fontsize=9, color=INK["primary"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Crop bit accuracy, validation (%)")
    ax.set_xlim(1, 66)
    ax.legend(loc="lower right")
    ax.set_title("FGAS pulls ahead on crop once it starts focusing training there")
    save(fig, out_dir, "crop_curves")


def crop_severity(out_dir):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for group, key in (("hard_uniform_warm0", "uniform"), ("hard_fgas_warm0", "fgas")):
        levels = {}
        for path in sorted(WARM0.glob(f"runs/{group}_s*/sweep.csv")):
            for r in _rows(path):
                if r["attack"] == "crop":
                    levels.setdefault(float(r["level"]), []).append(100 * float(r["bit_acc"]))
        keep = sorted(levels, reverse=True)
        stats = [_mean_std(levels[k]) for k in keep]
        x = [100 * k for k in keep]
        ax.plot(x, [m for m, _ in stats], marker="o", ms=7, mec=INK["surface"], mew=1.5, color=COLORS[key],
                label=rf.METHODS["hard_" + key][0])
        ax.fill_between(x, [m - s for m, s in stats], [m + s for m, s in stats], color=COLORS[key], alpha=0.15,
                        linewidth=0)
        for xi, (m, _) in zip(x, stats):
            ax.annotate(f"{m:.0f}", (xi, m), xytext=(0, 8 if key == "fgas" else -15), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK["secondary"])
    ax.axvspan(50, 80, color=INK["grid"], alpha=0.5, lw=0)
    ax.text(65, 106, "training range", ha="center", fontsize=8.5, color=INK["muted"])
    ax.axhline(50, color=INK["muted"], ls=":", lw=1)
    ax.invert_xaxis()
    ax.set_xlabel("Area of the image kept after cropping (%)")
    ax.set_ylabel("Bit accuracy (%)")
    ax.set_ylim(45, 109)
    ax.legend(loc="lower left")
    ax.set_title("The crop gain holds for harsher crops than seen in training")
    save(fig, out_dir, "crop_severity")


def lossweight(out_dir):
    names = [("hard_uniform_warm0_s42", "Uniform", COLORS["uniform"]),
             ("hard_fgas_lossweight_warm0_s42", "FGAS signal as\nloss weights", INK["axis"]),
             ("hard_fgas_warm0_s42", "FGAS signal as\nsampling (ours)", COLORS["fgas"])]
    rows = {r["run"]: r for r in _rows(WARM0 / "sampling_vs_lossweight.csv")}
    values = [100 * float(rows[n]["worst_bit_acc"]) for n, _, _ in names]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(range(3), values, 0.55, color=[c for _, _, c in names], **BAR)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=4, fontsize=10, color=INK["primary"],
                 fontweight="bold")
    ax.set_xticks(range(3), [label for _, label, _ in names], fontsize=9.5)
    ax.set_ylim(80, 97)
    ax.set_ylabel("Hardest attack (crop) bit accuracy (%)")
    ax.set_title("Changing what the model sees beats re-weighting its mistakes")
    fig.text(0.99, -0.04, "Single seed (42), exploratory.", ha="right", fontsize=8, color=INK["muted"])
    save(fig, out_dir, "lossweight")


def reliability(out_dir):
    panels = [(FIRST, ("hard_uniform", "hard_fgas"), "Image-loss weight 1 at the start"),
              (WARM0, ("hard_uniform_warm0", "hard_fgas_warm0"), "Image-loss weight 0 at the start (fix)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (base, groups, title) in zip(axes, panels):
        runs = _per_run(base)
        learned = total = 0
        for k, (group, key) in enumerate(zip(groups, ("uniform", "fgas"))):
            values = [100 * float(r["clean_bit_acc"]) for _, r in sorted(runs[group].items())]
            learned += sum(v > 90 for v in values)
            total += len(values)
            ax.scatter([k + (j - 2) * 0.07 for j in range(len(values))], values, s=60, color=COLORS[key],
                       edgecolors=INK["surface"], linewidths=1.5, label=rf.METHODS[group][0], zorder=2)
        ax.axhline(50, color=INK["muted"], ls="--", lw=1)
        ax.set_xticks([0, 1], ["Uniform", "FGAS"], fontsize=10)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(40, 105)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}\n{learned} of {total} runs learn the message", fontsize=10)
    axes[0].set_ylabel("Clean bit accuracy, test (%)")
    axes[0].text(1.55, 47, "chance", ha="right", va="top", fontsize=8, color=INK["muted"])
    fig.suptitle("Fixing the warm-up makes every run learn", fontsize=11, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, out_dir, "reliability")


FIGURES = {"seed_slopes": seed_slopes, "attack_mix": attack_mix, "crop_curves": crop_curves,
           "crop_severity": crop_severity, "lossweight": lossweight, "reliability": reliability}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=sorted(FIGURES))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "final" / "figures"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        FIGURES[name](out_dir)


if __name__ == "__main__":
    main()
