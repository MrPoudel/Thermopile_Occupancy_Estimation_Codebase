"""Run the occupancy-counting benchmark and emit one results matrix.

Matrix axes:
    sensor (2) x method (5) x training configuration (3) x test block (2)

Training configurations:
    clean | interference | mixed

Test targets follow the manuscript protocol: all methods (rule-based counter,
feature-based ML, and temporal CNN) are scored on the same frames 16..600 of
each test block (585 targets per class), aligned to the longer 16-frame CNN
window so every method is evaluated on an identical set of test instances.

Stages (each writes only its own cells into results_matrix.json, so the other
methods keep the values from their last run):

    python -m experiments.run_experiments                    # everything
    python -m experiments.run_experiments --stage classical  # rule-based only
    python -m experiments.run_experiments --stage ml         # feature ML only
    python -m experiments.run_experiments --stage cnn        # CNN only (slow)
    python -m experiments.run_experiments --stage tests      # no training at all

`--stage tests` re-scores the saved models: the stored rule-based parameters,
the pickled ML models, and the saved CNN weights with their stored training
normalization statistics.  It never fits anything.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import classical_counter as classical
from . import thermal_lib as tl


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _env_seeds(name: str, default: Sequence[int]) -> Tuple[int, ...]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return tuple(default)
    parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip() != "")
    if not parsed:
        raise ValueError(f"{name} is set but contains no valid seed values")
    return parsed


CNN_SEEDS = _env_seeds("EXP_CNN_SEEDS", (0, 1, 2))
CNN_EPOCHS = _env_int("EXP_CNN_EPOCHS", 100)
CNN_BATCH = _env_int("EXP_CNN_BATCH", 32)
CNN_PATIENCE = _env_int("EXP_CNN_PATIENCE", 10)
EXPORT_SPLITS = (
    os.getenv("EXP_EXPORT_SPLITS", "").strip().lower() in {"1", "true", "yes", "on"}
    or os.getenv("EXP_EXPORT_SPLITS_CSV", "0").strip().lower() in {"1", "true", "yes", "on"}
)
SPLIT_EXPORT_ROOT = tl.OUTPUT_ROOT / "splits_csv"
SPLIT_EXPORT_CNN_ROOT = tl.OUTPUT_ROOT / "splits_cnn"

ANSI_CYAN = "\033[1;36m"
ANSI_GREEN = "\033[1;32m"
ANSI_RESET = "\033[0m"


def _fmt_duration(seconds: float) -> str:
    clamped = max(0.0, float(seconds))
    hours = int(clamped // 3600)
    mins = int((clamped % 3600) // 60)
    secs = clamped % 60.0
    if hours:
        return f"{hours:02d}:{mins:02d}:{secs:04.1f}"
    return f"{mins:02d}:{secs:04.1f}"


def _ml_window_feature_names() -> List[str]:
    names: List[str] = []
    for window_idx in range(tl.WINDOW_ML):
        for feature in tl.FEATURE_NAMES:
            names.append(f"w{window_idx + 1}_{feature}")
    return names


def _write_ml_split_csv(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["label", *_ml_window_feature_names()]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row_x, label in zip(x, y):
            writer.writerow([int(label), *[f"{float(v):.6f}" for v in row_x]])


def _write_cnn_split_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=x.astype(np.float32), y=y.astype(np.int64))

TRAIN_CONFIGS = {
    "clean": ("normal",),
    "interference": ("interference",),
    "mixed": ("normal", "interference"),
}
METHODS = ("rule_based", "logistic_regression", "svm", "random_forest", "cnn")
METHOD_LABEL = {
    "rule_based": "Rule-based",
    "logistic_regression": "Logistic Regression",
    "svm": "SVM",
    "random_forest": "Random Forest",
    "cnn": "Temporal CNN",
}

MODEL_ROOT = tl.OUTPUT_ROOT / "models"

# Tag describing what the CNN was fed.  It is stored with every CNN cell so that
# `--stage tests` refuses to score saved weights that were trained on a
# different input representation.  Bump it whenever the CNN input changes.
CNN_INPUT_TAG = "raw_frames"


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    result = tl.metrics(y_true, y_pred)
    result.update(tl.detection_metrics(y_true, y_pred))
    return result


def _stack_windows(parts: List[np.ndarray], shape_tail: Tuple[int, ...], dtype) -> np.ndarray:
    if not parts:
        return np.empty((0,) + shape_tail, dtype=dtype)
    return np.concatenate(parts, axis=0)


def _temporal_features(domains: Dict[str, tl.DomainData], names: Sequence[str], split: str
                       ) -> Tuple[np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    window = tl.split_window(split)
    # On the test split, drop the leading windows so the ML models are scored on the
    # same frames-16..600 targets as the rule-based method and CNN (COMMON_TEST_OFFSET).
    leading_drop = tl.WINDOW_CNN - tl.WINDOW_ML if split == "test" else 0

    for domain_name in names:
        domain = domains[domain_name]
        for label in sorted(domain.stream_features):
            frame_features = domain.stream_features[label][window]
            windows = tl.sliding_windows(frame_features, tl.WINDOW_ML)
            if leading_drop:
                windows = windows[leading_drop:]
            if windows.shape[0] == 0:
                continue
            features.append(windows.reshape(windows.shape[0], -1).astype(np.float32))
            labels.append(np.full(windows.shape[0], label, dtype=np.int64))

    x = _stack_windows(features, (tl.WINDOW_ML * len(tl.FEATURE_NAMES),), np.float32)
    y = _stack_windows(labels, (), np.int64)
    return x, y


def _temporal_frames_for_sensor(domains: Dict[str, tl.DomainData], names: Sequence[str], split: str,
                                sensor: str) -> Tuple[np.ndarray, np.ndarray]:
    frames: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    window = tl.split_window(split)

    for domain_name in names:
        domain = domains[domain_name]
        for label in sorted(domain.stream_frames):
            # CNN consumes raw thermal frames directly (no residual/background subtraction).
            raw_frames = domain.stream_frames[label][window]
            windows = tl.sliding_windows(raw_frames, tl.WINDOW_CNN)
            if windows.shape[0] == 0:
                continue
            frames.append(windows.astype(np.float32))
            labels.append(np.full(windows.shape[0], label, dtype=np.int64))

    grid = int(tl.SENSORS[sensor]["grid"])
    if not frames:
        return np.empty((0, tl.WINDOW_CNN, grid, grid), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(frames, axis=0), np.concatenate(labels, axis=0)


# ---------------------------------------------------------------------------
# Feature-based models
# ---------------------------------------------------------------------------
def build_sklearn_models() -> Dict[str, object]:
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000)),
        ]),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=10.0, gamma="scale")),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        ),
    }


# ---------------------------------------------------------------------------
# Temporal 3D CNN
# ---------------------------------------------------------------------------
def build_cnn(input_shape, seed: int):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.keras.utils.set_random_seed(seed)
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv3D(16, (3, 3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling3D((2, 2, 2)),
        layers.Conv3D(32, (3, 3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling3D((2, 2, 2)),
        layers.GlobalAveragePooling3D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(tl.N_CLASSES, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_cnn(sensor: str, config: str, x_train, y_train, x_val, y_val,
            test_sets: Dict[str, tuple], model_dir: Path) -> Dict[str, Dict]:
    """Train 3D CNN with fixed seeds and score seed-averaged predictions."""
    import tensorflow as tf

    model_dir.mkdir(parents=True, exist_ok=True)

    mean = float(x_train.mean())
    std = float(x_train.std()) or 1.0

    def norm(a):
        return (((a - mean) / std)[..., None]).astype(np.float32)

    xt, xv = norm(x_train), norm(x_val)
    probabilities: Dict[str, List[np.ndarray]] = {name: [] for name in test_sets}
    seed_accuracy: Dict[str, List[float]] = {name: [] for name in test_sets}
    saved_paths: List[str] = []

    for seed in CNN_SEEDS:
        seed_started = time.perf_counter()
        print(
            f"       [CNN] {sensor} {config}: seed={seed} training "
            f"(train_windows={len(y_train)}, val_windows={len(y_val)}) ...",
            flush=True,
        )
        model = build_cnn(xt.shape[1:], seed)
        history = model.fit(
            xt,
            y_train,
            validation_data=(xv, y_val),
            epochs=CNN_EPOCHS,
            batch_size=CNN_BATCH,
            verbose=2,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=CNN_PATIENCE,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=4,
                    min_lr=1e-5,
                ),
            ],
        )
        epochs_ran = len(history.history.get("loss", []))
        best_val = max(history.history.get("val_accuracy", [0.0]))
        print(
            f"       [CNN] {sensor} {config}: seed={seed} done "
            f"(epochs={epochs_ran}, best_val_acc={best_val:.4f}, "
            f"time={ANSI_CYAN}{_fmt_duration(time.perf_counter() - seed_started)}{ANSI_RESET})",
            flush=True,
        )

        model_path = model_dir / f"cnn_{sensor}_{config}_seed{seed}.keras"
        model.save(model_path)
        saved_paths.append(str(model_path))

        for name, (x_test, y_test) in test_sets.items():
            p = model.predict(norm(x_test), verbose=0)
            probabilities[name].append(p)
            seed_accuracy[name].append(float((p.argmax(1) == y_test).mean()))
        tf.keras.backend.clear_session()

    results = {}
    for name, (_, y_test) in test_sets.items():
        y_pred = np.mean(probabilities[name], axis=0).argmax(1)
        result = _score(y_test, y_pred)
        result["seed_accuracy_mean"] = float(np.mean(seed_accuracy[name]))
        result["seed_accuracy_std"] = float(np.std(seed_accuracy[name]))
        result["model_paths"] = saved_paths
        result["train_mean"] = mean
        result["train_std"] = std
        result["cnn_input"] = CNN_INPUT_TAG
        results[name] = result
    return results


# ---------------------------------------------------------------------------
# Scoring saved models (no training)
# ---------------------------------------------------------------------------
def score_cnn_saved(sensor: str, config: str, test_sets: Dict[str, tuple],
                    model_dir: Path, mean: float, std: float) -> Dict[str, Dict]:
    """Re-score saved CNN weights.  Never fits; the CNN stage is the only place
    that trains, so the models and their normalization statistics are reused
    exactly as produced by that run."""
    import tensorflow as tf

    paths = [model_dir / f"cnn_{sensor}_{config}_seed{seed}.keras" for seed in CNN_SEEDS]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"missing CNN weights for {sensor}/{config}: {', '.join(str(p) for p in missing)}. "
            "Run `--stage cnn` first."
        )

    def norm(a):
        return (((a - mean) / std)[..., None]).astype(np.float32)

    probabilities: Dict[str, List[np.ndarray]] = {name: [] for name in test_sets}
    seed_accuracy: Dict[str, List[float]] = {name: [] for name in test_sets}
    for path in paths:
        model = tf.keras.models.load_model(path)
        for name, (x_test, y_test) in test_sets.items():
            p = model.predict(norm(x_test), verbose=0)
            probabilities[name].append(p)
            seed_accuracy[name].append(float((p.argmax(1) == y_test).mean()))
        tf.keras.backend.clear_session()

    results = {}
    for name, (_, y_test) in test_sets.items():
        result = _score(y_test, np.mean(probabilities[name], axis=0).argmax(1))
        result["seed_accuracy_mean"] = float(np.mean(seed_accuracy[name]))
        result["seed_accuracy_std"] = float(np.std(seed_accuracy[name]))
        result["model_paths"] = [str(p) for p in paths]
        result["train_mean"] = mean
        result["train_std"] = std
        result["cnn_input"] = CNN_INPUT_TAG
        results[name] = result
    return results


def score_ml_saved(config_model_dir: Path, name: str,
                   test_features: Dict[str, tuple]) -> Dict[str, Dict]:
    """Re-score a pickled ML model on both test blocks."""
    path = config_model_dir / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}. Run `--stage ml` first.")
    with path.open("rb") as handle:
        model = pickle.load(handle)
    out = {}
    for label, (x_test, y_test) in test_features.items():
        result = _score(y_test, model.predict(x_test))
        result["model_path"] = str(path)
        out[label] = result
    return out


# ---------------------------------------------------------------------------
# Results file: load / merge / save
# ---------------------------------------------------------------------------
RESULTS_PATH = tl.OUTPUT_ROOT / "results_matrix.json"


def protocol_block() -> Dict[str, object]:
    return {
        "frames_per_class": tl.FRAMES_PER_CLASS,
        "fps": tl.FPS,
        "train": [tl.TRAIN_SLICE.start, tl.TRAIN_SLICE.stop],
        "val": [tl.VAL_SLICE.start, tl.VAL_SLICE.stop],
        "test": [tl.TEST_SLICE.start, tl.TEST_SLICE.stop],
        "embargo_frames": 50,
        "window_ml": tl.WINDOW_ML,
        "window_cnn": tl.WINDOW_CNN,
        "common_eval_frame_index_start": tl.COMMON_TEST_OFFSET + 1,
        "common_eval_targets_per_class": tl.TEST_SLICE.stop - tl.TEST_SLICE.start - tl.COMMON_TEST_OFFSET,
        "ml_eval_targets_per_class": tl.TEST_SLICE.stop - tl.TEST_SLICE.start - tl.COMMON_TEST_OFFSET,
        "cnn_seeds": list(CNN_SEEDS),
        "features": tl.FEATURE_NAMES,
    }


def load_results() -> Dict[str, object]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"protocol": protocol_block(), "methods": list(METHODS), "sensors": {}}


def save_results(results: Dict[str, object]) -> None:
    tl.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {RESULTS_PATH}")


def sensor_slot(results: Dict[str, object], sensor: str) -> Dict[str, object]:
    """Return the (existing or fresh) entry for `sensor`, leaving other methods
    untouched so a single-stage run never discards the rest of the matrix."""
    sensors = results.setdefault("sensors", {})
    slot = sensors.setdefault(sensor, {})
    slot["sensor"] = sensor
    slot["label"] = tl.SENSORS[sensor]["label"]
    slot.setdefault("cells", {})
    for method in METHODS:
        slot["cells"].setdefault(method, {})
    return slot


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
ML_NAMES = ("logistic_regression", "svm", "random_forest")


def _prepare(sensor: str):
    print(f"\n=== {tl.SENSORS[sensor]['label']} ===", flush=True)
    print("  reading input CSV streams and calibrating background ...", flush=True)
    background = tl.calibrate_background(sensor)
    print("  extracting per-frame engineered features from the residual stream ...", flush=True)
    domains = {d: tl.prepare_domain(sensor, d, background) for d in tl.DOMAINS}

    test_features, test_frames = {}, {}
    for domain in tl.DOMAINS:
        label = tl.DOMAIN_LABEL[domain]
        test_features[label] = _temporal_features(domains, (domain,), "test")
        test_frames[label] = _temporal_frames_for_sensor(domains, (domain,), "test", sensor)

    split_sizes = {
        "frames_per_domain": {s: int(domains["normal"].labels[s].size) for s in tl.SPLITS},
        "window_ml": tl.WINDOW_ML,
        "window_cnn": tl.WINDOW_CNN,
        "common_targets_per_class": int(tl.TEST_SLICE.stop - tl.TEST_SLICE.start - tl.COMMON_TEST_OFFSET),
    }
    print(
        "  frames per domain: "
        f"train={split_sizes['frames_per_domain']['train']} "
        f"val={split_sizes['frames_per_domain']['val']} "
        f"test={split_sizes['frames_per_domain']['test']}",
        flush=True,
    )
    return background, domains, test_features, test_frames, split_sizes


def _params_from_dict(payload: Dict[str, object]) -> classical.ClassicalParams:
    return classical.ClassicalParams(
        tau=float(payload["tau"]),
        min_area=int(payload["min_area"]),
        area_per_person=float(payload["area_per_person"]),
    )


def stage_classical(sensor: str, domains, cache: classical.StreamCache,
                    slot: Dict[str, object], tune_params: bool) -> None:
    """Rule-based counter.  With tune_params=False the stored validation-selected
    parameters are reused and only the evaluation is repeated."""
    if tune_params:
        print("  tuning rule-based parameters on the validation blocks ...", flush=True)
        params = {
            "clean": classical.tune(sensor, domains, ("normal",), cache),
            "interference": classical.tune(sensor, domains, ("interference",), cache),
        }
    else:
        stored = slot.get("rule_based_params")
        if not stored:
            raise KeyError(f"no stored rule_based_params for {sensor}. Run `--stage classical` first.")
        params = {name: _params_from_dict(payload) for name, payload in stored.items()}
        print("  reusing stored rule-based parameters (no tuning)", flush=True)

    domain_for = {"clean": domains["normal"], "interference": domains["interference"]}
    for config in TRAIN_CONFIGS:
        for label in ("clean", "interference"):
            slot["cells"]["rule_based"][f"{config}->{label}"] = classical.evaluate(
                sensor, domain_for[label], params[label], cache,
                split="test", start_offset=tl.COMMON_TEST_OFFSET,
            )

    slot["rule_based_params"] = {
        name: {"tau": p.tau, "min_area": p.min_area, "area_per_person": p.area_per_person}
        for name, p in params.items()
    }

    # Ablation on the interference test block, with and without static-object
    # rejection, for both parameter sets:
    #   clean_tuned        - parameters carried over from the clean domain.
    #                        This is also the strict cross-domain transfer
    #                        result of the rule-based counter.
    #   interference_tuned - the configuration reported in the interference rows.
    print("  computing static-object-rejection ablation ...", flush=True)
    ablation: Dict[str, Dict[str, Dict]] = {}
    for tuned_on, base in (("clean_tuned", params["clean"]),
                           ("interference_tuned", params["interference"])):
        ablation[tuned_on] = {}
        for reject in (True, False):
            p = classical.ClassicalParams(
                base.tau, base.min_area, base.area_per_person, reject_static=reject,
            )
            result = classical.evaluate(
                sensor, domains["interference"], p, cache,
                split="test", start_offset=tl.COMMON_TEST_OFFSET,
            )
            ablation[tuned_on]["with_tracking" if reject else "without_tracking"] = {
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "mae": result["mae"],
                "false_alarm_rate": result["false_alarm_rate"],
                "per_class_recall": result["per_class_recall"],
            }
    slot["tracking_ablation"] = ablation

    for config in TRAIN_CONFIGS:
        row = " ".join(
            f"{label}={slot['cells']['rule_based'][f'{config}->{label}']['macro_f1']:.3f}"
            for label in ("clean", "interference")
        )
        print(f"     rule-based [{config:12s}] macro-F1 {row}", flush=True)


def stage_ml(sensor: str, domains, test_features, slot: Dict[str, object], train: bool) -> None:
    for config, train_domains in TRAIN_CONFIGS.items():
        config_model_dir = MODEL_ROOT / sensor / config
        config_model_dir.mkdir(parents=True, exist_ok=True)

        if train:
            x_train, y_train = _temporal_features(domains, train_domains, "train")
            x_val, y_val = _temporal_features(domains, train_domains, "val")

            if EXPORT_SPLITS:
                export_dir = SPLIT_EXPORT_ROOT / sensor / config / "ml"
                _write_ml_split_csv(export_dir / "train.csv", x_train, y_train)
                _write_ml_split_csv(export_dir / "val.csv", x_val, y_val)
                for label, (x_test, y_test) in test_features.items():
                    _write_ml_split_csv(export_dir / f"test_{label}.csv", x_test, y_test)
                print(f"     [export] wrote ML split CSVs: {export_dir}", flush=True)

            for name, model in build_sklearn_models().items():
                started = time.perf_counter()
                print(f"     [ML] {config}: fitting {name} ...", flush=True)
                model.fit(x_train, y_train)
                with (config_model_dir / f"{name}.pkl").open("wb") as handle:
                    pickle.dump(model, handle)
                for label, (x_test, y_test) in test_features.items():
                    result = _score(y_test, model.predict(x_test))
                    result["model_path"] = str(config_model_dir / f"{name}.pkl")
                    result["train_windows"] = int(y_train.size)
                    result["val_windows"] = int(y_val.size)
                    slot["cells"][name][f"{config}->{label}"] = result
                print(
                    f"     [ML] {name} done: "
                    f"clean={slot['cells'][name][f'{config}->clean']['macro_f1']:.3f} "
                    f"interference={slot['cells'][name][f'{config}->interference']['macro_f1']:.3f} "
                    f"time={ANSI_CYAN}{_fmt_duration(time.perf_counter() - started)}{ANSI_RESET}",
                    flush=True,
                )
        else:
            for name in ML_NAMES:
                scored = score_ml_saved(config_model_dir, name, test_features)
                for label, result in scored.items():
                    previous = slot["cells"][name].get(f"{config}->{label}", {})
                    for key in ("train_windows", "val_windows"):
                        if key in previous:
                            result[key] = previous[key]
                    slot["cells"][name][f"{config}->{label}"] = result
                print(
                    f"     [ML] {config}: scored saved {name}: "
                    f"clean={slot['cells'][name][f'{config}->clean']['macro_f1']:.3f} "
                    f"interference={slot['cells'][name][f'{config}->interference']['macro_f1']:.3f}",
                    flush=True,
                )


def stage_cnn(sensor: str, domains, test_frames, slot: Dict[str, object], train: bool) -> None:
    for config, train_domains in TRAIN_CONFIGS.items():
        config_model_dir = MODEL_ROOT / sensor / config
        config_model_dir.mkdir(parents=True, exist_ok=True)

        if train:
            print(
                f"     [CNN cfg] {config}: seeds={CNN_SEEDS} epochs={CNN_EPOCHS} "
                f"batch={CNN_BATCH} patience={CNN_PATIENCE}",
                flush=True,
            )
            xf_train, yf_train = _temporal_frames_for_sensor(domains, train_domains, "train", sensor)
            xf_val, yf_val = _temporal_frames_for_sensor(domains, train_domains, "val", sensor)
            if EXPORT_SPLITS:
                export_dir = SPLIT_EXPORT_CNN_ROOT / sensor / config / "cnn"
                _write_cnn_split_npz(export_dir / "train.npz", xf_train, yf_train)
                _write_cnn_split_npz(export_dir / "val.npz", xf_val, yf_val)
                for label, (x_test, y_test) in test_frames.items():
                    _write_cnn_split_npz(export_dir / f"test_{label}.npz", x_test, y_test)
                print(f"     [export] wrote CNN split NPZs: {export_dir}", flush=True)
            started = time.perf_counter()
            results = run_cnn(sensor, config, xf_train, yf_train, xf_val, yf_val,
                              test_frames, config_model_dir)
            for label, result in results.items():
                result["train_windows"] = int(yf_train.size)
                result["val_windows"] = int(yf_val.size)
                slot["cells"]["cnn"][f"{config}->{label}"] = result
            print(
                f"     [CNN] {config} done: time="
                f"{ANSI_GREEN}{_fmt_duration(time.perf_counter() - started)}{ANSI_RESET}",
                flush=True,
            )
        else:
            reference = slot["cells"]["cnn"].get(f"{config}->clean", {})
            if "train_mean" not in reference or "train_std" not in reference:
                raise KeyError(
                    f"no stored CNN normalization statistics for {sensor}/{config}. "
                    "Run `--stage cnn` once before `--stage tests`."
                )
            stored_input = reference.get("cnn_input")
            if stored_input != CNN_INPUT_TAG:
                raise ValueError(
                    f"saved CNN weights for {sensor}/{config} were trained on input "
                    f"'{stored_input}' but the pipeline now produces '{CNN_INPUT_TAG}'. "
                    "Scoring them would be invalid -- rerun `--stage cnn`."
                )
            results = score_cnn_saved(sensor, config, test_frames, config_model_dir,
                                      float(reference["train_mean"]), float(reference["train_std"]))
            for label, result in results.items():
                for key in ("train_windows", "val_windows"):
                    if key in reference:
                        result[key] = reference[key]
                slot["cells"]["cnn"][f"{config}->{label}"] = result
            print(
                f"     [CNN] {config}: scored saved weights: "
                f"clean={slot['cells']['cnn'][f'{config}->clean']['macro_f1']:.3f} "
                f"interference={slot['cells']['cnn'][f'{config}->interference']['macro_f1']:.3f}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
STAGE_CHOICES = ("all", "classical", "ml", "cnn", "tests")


def run_stage(stage: str) -> None:
    do_classical = stage in ("all", "classical", "tests")
    do_ml = stage in ("all", "ml", "tests")
    do_cnn = stage in ("all", "cnn", "tests")
    train_models = stage != "tests"

    print(f"\nRunning experiments matrix -- stage: {stage}", flush=True)
    print(f"  methods this stage: "
          f"{'rule-based ' if do_classical else ''}"
          f"{'feature-ML ' if do_ml else ''}"
          f"{'temporal-CNN' if do_cnn else ''}", flush=True)
    print(f"  training enabled: {train_models}", flush=True)
    print(f"  all methods scored on frames {tl.COMMON_TEST_OFFSET + 1}..600 per class "
          f"({tl.TEST_SLICE.stop - tl.TEST_SLICE.start - tl.COMMON_TEST_OFFSET} targets)", flush=True)

    results = load_results()
    results["protocol"] = protocol_block()
    results["methods"] = list(METHODS)

    for sensor in tl.SENSORS:
        started = time.perf_counter()
        slot = sensor_slot(results, sensor)
        background, domains, test_features, test_frames, split_sizes = _prepare(sensor)
        slot["split_sizes"] = split_sizes

        if do_classical:
            stage_classical(sensor, domains, classical.StreamCache(), slot,
                            tune_params=train_models)
        if do_ml:
            stage_ml(sensor, domains, test_features, slot, train=train_models)
        if do_cnn:
            stage_cnn(sensor, domains, test_frames, slot, train=train_models)

        print(
            f"  sensor complete in "
            f"{ANSI_GREEN}{_fmt_duration(time.perf_counter() - started)}{ANSI_RESET}",
            flush=True,
        )
        save_results(results)   # checkpoint after each sensor

    save_results(results)
    print(f"models stored under {MODEL_ROOT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=STAGE_CHOICES, default="all",
                        help="which methods to run; 'tests' scores saved models without training")
    args = parser.parse_args()
    run_stage(args.stage)


if __name__ == "__main__":
    main()
