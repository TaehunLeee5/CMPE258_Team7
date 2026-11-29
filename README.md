# Failure-Guided Attack Sampling for Robust Neural Image Watermarking

**CMPE 258 · Team 7:** Niveditha Nandakumar Kamath, Sabari Iyyappan Duraipandian, Taehun Lee

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TaehunLeee5/CMPE258_Team7/blob/main/notebooks/demo_colab.ipynb)

A neural network hides a 32-bit message inside a photo so that it is barely visible, and a second network reads it back, even after the photo is cropped, compressed, blurred, resized or partly covered. We train the pair against these attacks and ask one question:

> **Does practising more on the attacks the model currently fails at make the watermark more robust where it is weakest?**

Our method, **Failure-Guided Attack Sampling (FGAS)**, regularly quizzes the model on each attack and shifts training towards the ones it gets wrong, like a student who spends more time on the chapters they keep failing.

## Highlights

Five seeds per method, all trained on a Colab Tesla T4, scored on 400 crops from **DIV2K images never used for training or model selection**:

| | Uniform sampling | **FGAS (ours)** |
|---|---|---|
| **Hardest attack (crop), bit accuracy** | 86.5% | **94.1%** (+7.5 pp, better on **5 of 5** seeds) |
| Cropped images with the **whole message** correct | 15.0% | **47.6%** (about 3×) |
| Average over the 7 training attacks | 97.3% | **98.4%** |
| Whole message correct, averaged over attacks | 73.9% | **78.3%** |
| Image quality (PSNR) | **36.2 dB** | 35.4 dB |

- FGAS is ahead on the hardest attack, the average and full-message accuracy **on every seed**, at a cost of 0.8 dB of image quality.
- The result **barely depends on the seed**: on crop, FGAS's five runs lie within 1.3 pp of each other, uniform's spread over 6.3 pp.
- The gain holds **beyond the training strength** (crop keeping only 50% of the image: 81.3% vs 71.5%), at **every image-quality level** we tried, and for **every FGAS setting** we varied.
- FGAS discovers on its own that crop needs about 35% of training instead of 14%, and puts the extra practice there.

![Uniform vs FGAS: headline metrics, mean ± std over 5 seeds](results/final/warm0/figures/key_metrics.png)

## How it works

![Pipeline](results/final/figures/pipeline.png)

- **Encoder** ([models.py](src/wm/models.py)): turns the 32 bits into a learned 16×16 message map, combines it with features of the photo, and adds a small residual: `watermarked = clamp(photo + residual, 0, 1)`.
- **Distortion layer** ([attacks.py](src/wm/attacks.py)): one attack per training batch, all differentiable: Gaussian noise σ 0.1, blur 9×9 σ 2, brightness ×0.3–1.7, resize ×0.25, JPEG quality 50–90, crop keeping 50–80% of the area, occlusion of 10–25%. Real JPEG Q50 and resize 0.5 + real JPEG are **only used at test time**.
- **Decoder**: a convolutional network that predicts the 32 bits.
- **Loss**: `λ · MSE(watermarked, photo) + BCE(predicted bits, message)`. λ (the image-loss weight) trades invisibility against robustness.

**Choosing the attack for each batch:**

| | How the attack is picked |
|---|---|
| **Uniform** (baseline) | each of the 7 attacks with probability 1/7, all run |
| **FGAS** (ours, [fgas.py](src/wm/fgas.py)) | every 2 epochs, measure bit accuracy per attack on held-out validation images, then set each attack's probability in proportion to its failure rate (1 − accuracy) |

FGAS's update, for K attacks with validation accuracy `acc_a`:

```
failure_a = 1 - acc_a
target_a  = floor + (1 - K * floor) * failure_a / Σ_b failure_b     (floor = 0.05: no attack ever disappears)
p_a       = 0.5 * p_a(previous) + 0.5 * target_a                     (momentum: no sudden swings)
```

FGAS can be read as a cheap approximation of **distributionally robust optimisation**: it aims to minimise the loss under the worst mix of attacks rather than the average one.

## Results

All numbers below: DIV2K test set, mean ± sample std over 5 seeds (42–46), image-loss weight 200, 60 epochs. Raw runs, tables and figures are in [results/final/warm0/](results/final/warm0/).

### Uniform vs FGAS

![Uniform vs FGAS: headline metrics](results/final/warm0/figures/key_metrics.png)

Both methods keep clean (no attack) bit accuracy at 99.89%. PSNR is 36.17 ± 0.47 dB for uniform and 35.37 ± 0.46 dB for FGAS. Full numbers: [main_comparison.md](results/final/warm0/main_comparison.md).

**Bit accuracy per attack.** FGAS lifts crop, the hardest attack, by 7.5 pp; every other attack stays at 98–100% for both methods, including the two test-only attacks.

![Uniform vs FGAS, bit accuracy per attack](results/final/warm0/figures/method_bars.png)

**Every run, one dot per seed.** All five FGAS runs sit above all five uniform runs on crop.

![every run, one dot per seed](results/final/warm0/figures/per_run_strip.png)

**Per-seed differences, FGAS − uniform:**

| Seed | 42 | 43 | 44 | 45 | 46 | Mean ± std |
|---|---|---|---|---|---|---|
| Hardest attack (pp) | +9.52 | +7.16 | +7.41 | +4.52 | +9.05 | **+7.53 ± 1.97** |
| Average over attacks (pp) | +1.24 | +1.27 | +0.99 | +0.54 | +1.37 | +1.08 ± 0.33 |
| Whole message (pp) | +3.07 | +8.61 | +3.32 | +0.14 | +6.79 | +4.39 ± 3.33 |
| PSNR (dB) | −0.51 | −1.40 | +0.37 | −1.41 | −1.08 | −0.80 ± 0.75 |

**Much less dependent on the seed.** On the hardest attack, the five FGAS runs lie within 1.3 pp of each other (93.5–94.8%, std 0.52), while the uniform runs spread over 6.3 pp (84.0–90.3%, std 2.38). The same holds for the average over attacks (std 0.06 vs 0.38 pp) and for whole messages under crop (std 1.97 vs 7.32 pp). So a single FGAS training run lands close to the FGAS average, while a single uniform run can land anywhere in a 6 pp range. (PSNR and noise accuracy vary about equally for both methods.)

![FGAS improves the hardest attack on every seed](results/final/figures/seed_slopes.png)

**Image-quality cost.** The price of the gain is 0.8 dB of PSNR. For scale: in our trade-off runs, uniform sampling gains only about 1.8 pp on the hardest attack per dB of image quality it gives up, so 0.8 dB would buy it roughly 1.4 pp, against FGAS's 7.5 pp. Full statistics, including the paired differences: [main_comparison_criterion.json](results/final/warm0/main_comparison_criterion.json).

### Why not just train more on crop from the start?

FGAS ends up giving crop about 35% of training batches instead of 14%. So we also trained a **static mix**: FGAS's average attack mix from two earlier FGAS runs (crop 0.345, noise 0.157, brightness 0.128, occlusion 0.125, jpeg 0.090, blur 0.082, resize 0.073), fixed from the first batch after the warm-up, with no adapting ([hard_static_warm0.yaml](configs/hard_static_warm0.yaml), same 5 seeds).

| | Uniform | Static mix | FGAS |
|---|---|---|---|
| Hardest attack (crop) | 86.52 ± 2.38% | 94.07 ± 1.20% | 94.05 ± 0.52% |
| Average over attacks | 97.28 ± 0.38% | 98.29 ± 0.36% | 98.36 ± 0.06% |
| PSNR | 36.17 dB | 35.22 dB | 35.37 dB |

The static mix matches FGAS (paired difference on the hardest attack: −0.01 ± 1.03 pp; [static_vs_fgas_criterion.json](results/final/warm0/static_vs_fgas_criterion.json)). So the gain comes from **training much more on the hardest attack**, and so does the image-quality cost. What FGAS contributes is **finding** that mix automatically, from validation failures, in a single run, without knowing in advance which attack is hardest or how much more practice it needs. The static mix was only possible because FGAS had found it. FGAS's runs were also more consistent across seeds than the static mix's (std 0.52 vs 1.20 pp on the hardest attack, 0.06 vs 0.36 pp on the average), so adapting during training gave more consistent results than fixing the mix.

![FGAS sampling probabilities over training, seed 42](results/final/warm0/figures/fgas_over_time.png)

FGAS moves crop from 14% to about 35% within the first few updates, taking batches mostly from blur, resize and JPEG, which are already near 100%.

### Stronger attacks than seen in training

![severity sweep](results/final/warm0/figures/severity_sweep.png)

| Attack (test only) | Uniform | FGAS |
|---|---|---|
| Crop, keep 50% | 71.5% | **81.3%** |
| Crop, keep 35% | 57.1% | **62.7%** |
| Occlusion 55% | 87.8% | **88.7%** |
| Noise σ 0.2 | **87.0%** | 85.5% |
| Real JPEG quality 10 | **73.1%** | 71.0% |

The crop gain carries over to much harsher crops. FGAS gives up 1.5–2 pp on very strong noise and the harshest JPEG: the price of focusing on the worst attack instead of the average.

### At matched image quality

Single seed (42), image-loss weight 100 / 200 / 400 ([results/final/variants/](results/final/variants/)):

![trade-off](results/final/variants/figures/trade_off.png)

| Image weight | Method | PSNR | Hardest attack | Average |
|---|---|---|---|---|
| 100 | Uniform | 33.77 dB | 90.35% | 98.18% |
| 100 | FGAS | 33.33 dB | **94.76%** | 98.61% |
| 200 | Uniform | 36.04 dB | 86.30% | 97.49% |
| 200 | FGAS | 35.70 dB | **93.66%** | 98.29% |
| 400 | Uniform | 37.71 dB | 86.11% | 97.20% |
| 400 | FGAS | **37.92 dB** | **91.60%** | 97.50% |

The FGAS curve lies above the uniform one at every quality level. At weight 400 FGAS is **both** more robust (+5.5 pp) **and** less visible (+0.21 dB).

### FGAS settings (ablations)

Single seed (42); each variant changes one setting ([configs/](configs/), checked by `tests/test_configs.py`):

![ablations](results/final/variants/figures/ablations.png)

| Variant | PSNR | Hardest attack |
|---|---|---|
| Uniform (reference) | 36.04 dB | 86.30% |
| FGAS default (floor 0.05, update every 2 epochs) | 35.70 dB | 93.66% |
| floor 0.02 | 35.36 dB | 94.27% |
| floor 0.10 | 35.43 dB | 92.21% |
| update every epoch | 35.30 dB | 94.80% |
| update every 5 epochs | 35.87 dB | 93.10% |
| failure squared (power 2) | 35.26 dB | 94.52% |

Every variant beats uniform by 5.9–8.5 pp: the method does not depend on careful tuning. With one seed, the variants should not be ranked against each other.

**Re-weighting sampling vs re-weighting the loss** (seed 42). Instead of drawing hard attacks more often, the loss of hard attacks can be multiplied up (as in Group DRO). Using the same FGAS signal both ways: hardest attack 84.00% (uniform) → 91.20% (loss weighting) → **93.52% (sampling, FGAS)**, all at about 35.4–35.9 dB ([sampling_vs_lossweight.md](results/final/warm0/sampling_vs_lossweight.md)). On this seed, changing *what the model sees* works better than changing *how much each mistake counts*.

### What the watermark looks like

![original, watermarked, amplified difference](results/final/figures/figure1.png)

FGAS model, seed 42, three DIV2K test crops: original, watermarked, and the difference amplified 10×. At normal viewing size the watermark is hard to see; zoomed in, faint colour blocks are visible in flat regions.

### Training reliability

An earlier 5-seed attempt used an image-loss weight of 1 (instead of 0) during the first epochs. **4 of its 10 runs never learned the message** and stayed at 50% (chance) on every attack, including clean images. The cause is a race in epoch 2, before FGAS does anything: if the encoder shrinks its changes before the decoder has picked anything up, the signal stays far below the noise attack and never recovers. It hit both methods.

Setting the image-loss weight to **0 until the message is learned** removed the problem: a 12-epoch check on exactly the seeds that had failed learned the message in 6 of 6 runs, and all 15 runs above learned it. The earlier attempt's runs and tables are kept in [results/final/main/](results/final/main/) (FGAS was ahead by +7.4 and +4.9 pp on the two seeds where both methods learned); the diagnosis is in [#12](https://github.com/TaehunLeee5/CMPE258_Team7/issues/12).

### Limitations

- 128×128 crops and 32-bit messages; no higher resolutions or longer messages.
- The image-quality trade-off, ablations and loss-weighting comparison use a single seed.
- The watermark is not perceptually optimised (no GAN or LPIPS loss), so faint blocks can show when zoomed in.
- All results use one encoder architecture; whether the gain carries over to others is untested (see Future work).
- In this setting the adaptive schedule itself adds nothing over its final mix; whether adaptation helps when the hardest attack changes during training is untested.

### Future work

- **A second architecture.** The repository already includes a U-Net encoder with squeeze-and-excitation blocks (`model.encoder_type: unet_se`, [configs/hard_uniform_unet.yaml](configs/hard_uniform_unet.yaml), [configs/hard_fgas_unet.yaml](configs/hard_fgas_unet.yaml)). Adapting its training to this benchmark, for example injecting the message at every decoder stage rather than only at the bottleneck, needs more time; testing FGAS with it is the next step.
- **More seeds** for the image-quality trade-off, ablations and loss-weighting comparison.
- **Changing threats:** test whether adapting the mix during training helps when the hardest attack changes over time or across datasets.
- **Perceptual quality:** a perceptual (LPIPS) or adversarial image loss to remove the faint blocks visible when zoomed in.

## Demo

[notebooks/demo_colab.ipynb](notebooks/demo_colab.ipynb) launches a Gradio app in Colab with a public link: upload a photo, type a 4-character message, optionally resize the watermarked image by a chosen scale, and see the original, watermarked and attacked images, the decoded text and the number of wrong bits. The demo logic is in [src/wm/demo.py](src/wm/demo.py) and is unit-tested.

## Reproduce

**Official numbers come from Google Colab with a T4 GPU** via [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb): it downloads the data, runs any list of jobs, writes everything to Google Drive and resumes after a disconnect. Its job table already contains the runs below; set `MY_JOBS` and run all:

```python
for seed in (42, 43, 44, 45, 46):
    ALL_JOBS[f'hard_uniform_warm0_s{seed}'] = ('configs/hard_uniform_warm0.yaml', seed, [])
    ALL_JOBS[f'hard_fgas_warm0_s{seed}'] = ('configs/hard_fgas_warm0.yaml', seed, [])
    ALL_JOBS[f'hard_static_warm0_s{seed}'] = ('configs/hard_static_warm0.yaml', seed, [])
ALL_JOBS['hard_fgas_lossweight_warm0_s42'] = ('configs/hard_fgas_lossweight_warm0.yaml', 42, [])
```

The same steps from a terminal:

```bash
pip install -r requirements.txt                                     # install a CUDA build of torch first if needed
python -m pytest -q                                                 # unit tests, CPU only

# Data: COCO val2017 for training and validation (4500 / 500), DIV2K valid HR as the held-out test set
python scripts/download_coco.py --config configs/hard_base.yaml
python scripts/prepare_coco.py --config configs/hard_base.yaml
python scripts/download_div2k.py --splits valid
python scripts/prepare_div2k.py --splits val

# Train (60 epochs); best.pt is then scored on the DIV2K test set -> runs/<name>/best_test_eval.json
python scripts/train.py --config configs/hard_fgas_warm0.yaml --set experiment.name=hard_fgas_warm0_s42 experiment.seed=42
python scripts/sweep.py --checkpoint runs/hard_fgas_warm0_s42/best.pt --out runs/hard_fgas_warm0_s42/sweep.csv

# Tables, paired statistics and figures
W=results/final/warm0; R=$W/runs
python scripts/aggregate_seeds.py $R/hard_uniform_warm0_s* $R/hard_static_warm0_s* $R/hard_fgas_warm0_s* \
    --out $W/main_comparison --criterion hard_uniform_warm0 hard_fgas_warm0
python scripts/aggregate_seeds.py $R/hard_static_warm0_s* $R/hard_fgas_warm0_s* --out $W/static_vs_fgas \
    --criterion hard_static_warm0 hard_fgas_warm0
python scripts/aggregate_seeds.py $R/hard_uniform_warm0_s* $R/hard_static_warm0_s* $R/hard_fgas_warm0_s* \
    --no-group --out $W/per_run
python scripts/sweep.py --plot $R/hard_{uniform,fgas}_warm0_s*/sweep.csv --out $W/figures/severity_sweep.png
python scripts/report_figures.py --hard-dir $W --out-dir $W/figures --only key_metrics method_bars per_run_strip \
    --groups hard_uniform_warm0 hard_fgas_warm0
python scripts/report_figures.py --hard-dir $W --out-dir $W/figures --only fgas_over_time
python scripts/report_figures.py --out-dir results/final/figures --only pipeline
python scripts/figure1.py --checkpoint $R/hard_fgas_warm0_s42/best.pt --split test --indices 0 150 300 \
    --out results/final/figures/figure1.png
```

The trade-off and ablation runs (seed 42) use `configs/hard_{uniform,fgas}.yaml` with `--set train.image_loss_weight=100|400` and `configs/hard_fgas_{floor002,floor010,int1,int5,p2}.yaml`; all of them, with the weight-200 references, are in `results/final/variants/runs/`:

```bash
V=results/final/variants
python scripts/aggregate_seeds.py $V/runs/hard_*_w*_s42 $V/runs/hard_uniform_s42 $V/runs/hard_fgas_s42 --no-group --out $V/trade_off
python scripts/aggregate_seeds.py $V/runs/hard_fgas_{floor,int,p2}*_s42 $V/runs/hard_uniform_s42 $V/runs/hard_fgas_s42 \
    --no-group --out $V/ablations
python scripts/report_figures.py --hard-dir $V --variants-dir $V --out-dir $V/figures --only trade_off ablations
```

**Figures for slides** (per-seed gains, FGAS attack mix, crop accuracy over training, crop severity, sampling vs loss weighting, run reliability): `python scripts/presentation_figures.py` writes them to [results/final/figures/](results/final/figures/).

Any config value can be overridden with `--set key=value`. `--set data.synthetic=true train.epochs=2 data.test=null` runs a quick smoke test without downloading anything. Each run writes `config.yaml`, `run_info.json` (git commit, GPU, seed), `metrics.csv` (per-epoch accuracy per attack, PSNR, sampling probabilities), `best.pt`, `last.pt` (for resuming), `best_test_eval.json` and, for FGAS, `fgas_history.json`.

## Repository layout

```
configs/     hard_base.yaml (benchmark), hard_{uniform,fgas,static}_warm0.yaml (main result),
             hard_fgas_lossweight_warm0.yaml, hard_{uniform,fgas}.yaml + hard_fgas_*.yaml (trade-off, ablations),
             hard_*_unet.yaml (future work), baseline.yaml (shared defaults), archive/ (earlier stages)
src/wm/      data, messages, models (incl. optional U-Net + squeeze-and-excitation encoder), attacks,
             metrics, evaluate, fgas, trainer, demo
scripts/     download/prepare/validate data, train, evaluate, sweep, aggregate_seeds,
             report_figures, presentation_figures, figure1
notebooks/   train_colab.ipynb (training runs on Colab), demo_colab.ipynb (Gradio demo), archive/ (earlier stages)
tests/       pytest suite: shapes, gradients, attacks, metrics, FGAS, configs, training loop, figures, demo
results/     final/warm0 (main result), final/variants (trade-off, ablations), final/main (first 5-seed attempt),
             final/figures (pipeline, Figure 1, slide figures), archive/ (development history, see its README)
```

## Team contributions

| Member | Contributions |
|---|---|
| Sabari Iyyappan Duraipandian | Repo structure, data pipeline, encoder/decoder, distortion layer, attack-wise validation, FGAS and training integration; FGAS variants (loss-weighting mode, ablations), trade-off and ablation figures; warm-up diagnosis and fix, static-mix control, main results |
| Niveditha Nandakumar Kamath | Dataset and PSNR/SSIM validation, COCO pipeline and held-out test split, Figure 1, full-message and paired per-seed statistics, severity sweep, earlier 5-seed comparison, per-run strip plot, main-result runs for seeds 45–46 |
| Taehun Lee | Baseline experiment runs, robustness benchmark, tables and plots, U-Net + squeeze-and-excitation encoder option, Gradio demo |

## References

- J. Zhu, R. Kaplan, J. Johnson, L. Fei-Fei. *HiDDeN: Hiding Data With Deep Networks.* ECCV 2018.
- T. Sander et al. *Watermark Anything with Localized Messages.* ICLR 2025.
- *Lightweight-Mark.* ICML 2025.
- S. Sagawa, P. W. Koh, T. B. Hashimoto, P. Liang. *Distributionally Robust Neural Networks for Group Shifts.* ICLR 2020.
- T.-Y. Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV 2014.
- E. Agustsson, R. Timofte. *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study (DIV2K).* CVPRW 2017.
