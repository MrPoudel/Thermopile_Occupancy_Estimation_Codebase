# Thermopile-Based Occupancy Estimation
Code and data for benchmarking rule-based, feature-based machine learning, and temporal CNN occupancy counters using low-resolution thermopile array sensors (Grid-EYE 8×8 and HTPA 32×32) under clean and thermal interference conditions involving static heat sources.

This repository accompanies the manuscript *"From In-Domain Accuracy to Cross-Domain Robustness: Benchmarking Thermopile-Based Occupancy Estimation under Thermal Interference,"* which has been submitted to **MDPI Sensors** and is currently under review. The associated preprint and research artifacts are archived on Zenodo: https://doi.org/10.5281/zenodo.25249881.
Code and data for benchmarking rule-based, feature-based ML, and temporal-CNN
occupancy counters on low-resolution thermopile array sensors (Grid-EYE 8x8
and HTPA 32x32), under clean and interference (static heat source) conditions.

## What's here

```
Thermopile-Based Occupancy Estimation/
├── run_all.sh                  # entry point: reproduce the full benchmark
├── requirements.txt            # pinned Python dependencies
└── RuleBased_ML_CNN/
    ├── data/                   # input CSV frame streams (raw sensor data)
    │   ├── grideye8_8_normal/
    │   ├── grideye8_8_interference/
    │   ├── htpa32_32_normal/
    │   └── htpa32_32_interference/
    ├── experiments/            # all source code (Python package)
    │   ├── thermal_lib.py           # preprocessing, features, shared config
    │   ├── classical_counter.py     # rule-based baseline (background sub. + blob tracking)
    │   ├── run_experiments.py       # trains/evaluates ML (LogReg, SVM, RF) and CNN
    │   ├── make_paper_assets.py     # renders result tables and figures
    │   ├── sync_tables_into_paper.py
    │   ├── remake_classical_pipeline_figure.py
    │   └── make_optical_placeholders.py
    └── results/                # generated outputs (checked in for reproducibility)
        ├── results_matrix.json      # sensor x method x train-config x test-block scores
        ├── generated_tables*.tex    # LaTeX result tables
        ├── figures/                 # result figures (PNG)
        ├── models/                  # trained/saved model weights (.keras, .pkl)
        └── splits_csv/              # exported train/val/test splits (if requested)
```

## Data

Each sensor/condition folder contains one CSV per occupancy class (0-4
people), where each row is one frame of raw thermopile readings at 10 Hz:

- **Grid-EYE 8x8** (`grideye8_8_*`) — 64 pixels/frame.
- **HTPA 32x32** (`htpa32_32_*`) — 1024 pixels/frame.
- **normal** — clean room, no interfering heat sources.
- **interference** — a static heat source (a 100 W flood light) present in
  the scene, used to test robustness of background subtraction / learned
  models to non-occupant heat.

Recording protocol: 1800 frames per class at 10 Hz, split as train
(0-90 s), validation (95-115 s), and test (120-180 s). All methods are scored
on the same held-out frames (16-600 of each test block, 585 frames/class) so
results are directly comparable.

## Methods benchmarked

1. **Rule-based counter** (`classical_counter.py`) — background subtraction,
   adaptive thresholding, connected-component segmentation, centroid
   tracking, and static-object rejection; no learning.
2. **Feature-based ML** (`run_experiments.py`) — logistic regression, SVM,
   and random forest on engineered per-frame features.
3. **Temporal CNN** (`run_experiments.py`) — a 3D CNN over short frame
   windows.

Each method is trained/tuned under three training configurations (`clean`,
`interference`, `mixed`) and evaluated on both the clean and interference
test blocks, to quantify robustness and cross-domain degradation/recovery.

## Reproducing the results

Requires Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Then, from this directory:

```bash
./run_all.sh --tests        # fast (~2 min): re-score the saved models/params,
                             # regenerate results_matrix.json, tables and figures
./run_all.sh --classical    # retune + re-evaluate the rule-based counter only
./run_all.sh --ml           # retrain + re-evaluate logistic regression/SVM/RF
./run_all.sh --cnn          # retrain the temporal CNN (slow, hours; asks for confirmation)
./run_all.sh                # full run: retrains everything from scratch
```

Run `./run_all.sh --help` for all options. Each stage writes only its own
cells into `RuleBased_ML_CNN/results/results_matrix.json`, so running one
stage never discards another stage's results.

The manuscript-sync and PDF-build steps in `run_all.sh` are only relevant if
this code sits next to the paper's own LaTeX source tree; they are skipped
automatically here since this release ships code and data only.

## Citation

If you use this code or data, please cite the associated paper:

```
[BibTeX entry to be added on publication]
```

## License

Released under the MIT License — see [LICENSE](LICENSE).
