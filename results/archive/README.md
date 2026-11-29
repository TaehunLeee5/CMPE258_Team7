# Archive: development history

These folders hold runs from earlier stages of the project. They are kept for reference and are **not** the reported results; those are in [results/final/](../final/).

| Folder | What it is |
|---|---|
| `div2k_baseline/` | The first setup: DIV2K training, 4 attacks (noise, blur, brightness, resize), image-loss weight 20. Every attack reached ≥ 99.8% bit accuracy, so there were no failures for FGAS to adapt to, which led to the hardened benchmark. Includes the baseline checkpoint, its evaluation, the first FGAS probability update and the early figures (`scripts/report_figures.py` draws them from here). |
| `hardened_seed42/` | First single-seed run on the hardened benchmark (seed 42, image-loss weight 1 during the warm-up) and Experiment D (continuing the saturated DIV2K baseline with uniform or FGAS sampling, 3 seeds: no difference). The seed-42 runs are also in `results/final/main/runs/` and `results/final/variants/runs/`. |
| `unet_first_attempt/` | First runs of the optional U-Net + squeeze-and-excitation encoder. Adapting this encoder to the benchmark is future work (see the README). |

The calibration and continuation configs used at these stages are in [configs/archive/](../../configs/archive/), and the early Colab notebooks in [notebooks/archive/](../../notebooks/archive/).
