"""Shared building blocks for the thermal occupancy-counting benchmark.

Everything downstream is built on this module so all methods see the same
recordings and the same temporal split policy. Rule-based and feature ML share
the background-model/residual preprocessing path; the temporal CNN consumes raw
frame windows directly.

Nothing in this module ever looks at a ground-truth label while computing an
input representation.  Labels are only attached after the fact.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "results"

SENSORS: Dict[str, Dict[str, object]] = {
    "grideye8_8": {"grid": 8, "prefix": "grideye_", "scale": 1.0, "offset": 0.0, "label": "Grid-EYE 8x8"},
    "htpa32_32": {"grid": 32, "prefix": "htpa_", "scale": 0.1, "offset": -273.0, "label": "HTPA 32x32"},
}
DOMAINS = ("normal", "interference")
DOMAIN_LABEL = {"normal": "clean", "interference": "interference"}
CLASS_FILES = ("zero", "one", "two", "three", "four")
CLASS_TO_LABEL = {name: index for index, name in enumerate(CLASS_FILES)}
N_CLASSES = 5
WINDOW_ML = 8
WINDOW_CNN = 16
# Keep method comparisons aligned to the strictest temporal context.
COMMON_TEST_OFFSET = max(WINDOW_ML, WINDOW_CNN) - 1

# ---------------------------------------------------------------------------
# Temporal partitioning (Section "Dataset Construction and Recording Protocol")
# ---------------------------------------------------------------------------
# Each recording holds 1800 frames at 10 Hz.  Blocks are contiguous in
# time and separated by a 5 s (50 frame) embargo so that no frame adjacent to a
# training frame is ever scored.
FRAMES_PER_CLASS = 1800
FPS = 10
TRAIN_SLICE = slice(0, 900)      #   0.0 -  90.0 s   900 frames
EMBARGO_A = slice(900, 950)      #  90.0 -  95.0 s    50 frames (discarded)
VAL_SLICE = slice(950, 1150)     #  95.0 - 115.0 s   200 frames
EMBARGO_B = slice(1150, 1200)    # 115.0 - 120.0 s    50 frames (discarded)
TEST_SLICE = slice(1200, 1800)   # 120.0 - 180.0 s   600 frames
SPLITS = {"train": TRAIN_SLICE, "val": VAL_SLICE, "test": TEST_SLICE}

# ---------------------------------------------------------------------------
# Background model
# ---------------------------------------------------------------------------
# The background is calibrated once per sensor from the empty-room (class 0)
# training block of the CLEAN domain.  This mirrors a real installation: the
# room is empty and undisturbed at commissioning time.  The 100 W flood light
# is therefore NOT part of the background and must be rejected at runtime by
# the static-object tracker -- which is exactly the effect under study.
BG_ALPHA = 0.005          # slow selective update rate
BG_UPDATE_THRESH = {"grideye8_8": 1.0, "htpa32_32": 2.5}

# Each class is a separate session and the sessions differ in ambient
# temperature (the HTPA housing reads 15.7 degC in one recording and 19.2 degC
# in another).  A per-frame spatial-median offset is therefore removed after
# background subtraction, which cancels the uniform session drift while leaving
# the spatial structure -- occupants and the flood light -- untouched.
DC_CORRECT = True

# Preprocessing.  Two paths exist and they are deliberately different.
#
#   CNN path:
#       none.  The network consumes the raw thermal frames and is expected to
#       learn its own noise model.
#
#   Residual path (rule-based + feature ML):
#       spatial median for HTPA only, NO temporal smoothing.
#       Temporal smoothing attenuates exactly the motion cues these methods
#       depend on (centroid displacement, area change, dwell, drift), which is
#       what separates a moving occupant from the static flood light.  Enabling
#       it costs validation macro-F1 on both the classical counter and the
#       feature ML models, so the residual path skips it.
USE_SPATIAL_MEDIAN = {"grideye8_8": False, "htpa32_32": True}

# Segmentation threshold.  theta_t = tau + gamma_t, where tau is a free
# parameter selected on the validation block (like min_area and
# area_per_person) and gamma_t is a bootstrap term that decays to zero over the
# first BOOTSTRAP_FRAMES frames so early segmentation stays conservative while
# the background model matures.
#
# The earlier data-driven variant, theta_t = max(tau, median(D_t^+) + 0.5),
# was removed: median(D_t^+) grows with the number of warm pixels, so the
# threshold rose with occupancy (Grid-EYE interference: 1.50 K at 0-1 persons
# to 3.27 K at 4 persons), systematically under-segmenting crowded frames.
BOOTSTRAP_FRAMES = 50  # number of frames for bootstrap decay
BOOTSTRAP_DECAY_RATE = 0.95  # exponential decay for gamma_t

# Fixed detection threshold for the feature representation shared by the ML
# models.  The two sensors differ by roughly an order of magnitude in thermal
# contrast, so the threshold is set per sensor rather than globally.
FEATURE_THRESH = {"grideye8_8": 0.8, "htpa32_32": 2.0}
FEATURE_DWELL_GATE = {"grideye8_8": 1.0, "htpa32_32": 3.0}

# Static-object tracker
TRACK_MAX_DIST = {"grideye8_8": 2.5, "htpa32_32": 8.0}   # px, association gate
TRACK_STATIC_AGE = 30     # frames a track must survive before it can be called static
TRACK_STATIC_DIST = {"grideye8_8": 1.0, "htpa32_32": 3.0}  # px of motion over its life


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------
def load_recording(sensor: str, domain: str, class_name: str) -> np.ndarray:
    """Return one recording as a (frames, grid, grid) float32 array in degC.
    
    Grid-EYE: raw values are already in °C (scale=1.0, offset=0.0)
    HTPA: raw values are in deciKelvin, converted via (raw / 10) - 273
    """
    config = SENSORS[sensor]
    grid = int(config["grid"])
    pixels = grid * grid
    scale = float(config["scale"])
    offset = float(config.get("offset", 0.0))
    path = RAW_ROOT / f"{sensor}_{domain}" / f"{config['prefix']}{class_name}.csv"

    frames: List[np.ndarray] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        # These recordings have no header row: line 0 is already a frame.
        for row in reader:
            values = [float(part.strip().replace(",", ".")) for part in row[3:3 + pixels]]
            frames.append(np.asarray(values, dtype=np.float32) * scale + offset)
    array = np.stack(frames).reshape(-1, grid, grid)
    if array.shape[0] != FRAMES_PER_CLASS:
        raise ValueError(f"{path} holds {array.shape[0]} frames, expected {FRAMES_PER_CLASS}")
    return array


def load_domain(sensor: str, domain: str) -> Dict[int, np.ndarray]:
    """Return {label: (frames, grid, grid)} for all five occupancy classes."""
    return {CLASS_TO_LABEL[name]: load_recording(sensor, domain, name) for name in CLASS_FILES}


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def _spatial_median(sensor: str, stream: np.ndarray) -> np.ndarray:
    """3x3 spatial median for HTPA only (repairs broken/noisy pixels).

    Grid-EYE is left untouched: at 8x8 a median filter removes single-pixel
    thermal signatures that carry occupancy information.
    """
    if not USE_SPATIAL_MEDIAN[sensor]:
        return stream
    result = np.empty_like(stream)
    for t in range(stream.shape[0]):
        result[t] = ndimage.median_filter(stream[t], size=3)
    return result


def preprocess_residual(sensor: str, stream: np.ndarray) -> np.ndarray:
    """Residual path (rule-based + feature ML): spatial filtering only."""
    return _spatial_median(sensor, stream)


def calibrate_background(sensor: str) -> np.ndarray:
    """Per-pixel median of the empty clean room over the training block.

    Computed on the residual preprocessing path so that background and
    residual are consistent.  The median over 900 frames is itself a strong
    temporal filter, so no additional smoothing is needed here.
    """
    empty = load_recording(sensor, "normal", "zero")[TRAIN_SLICE]
    return np.median(preprocess_residual(sensor, empty), axis=0).astype(np.float32)


def background_subtract(sensor: str, stream: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Run the selective-update background model over a recording in time order.

    Returns the residual stack (frames, grid, grid).  Pixels that currently look
    like foreground are excluded from the update so that a stationary occupant
    is not absorbed into the background within a single session.  A per-frame
    spatial-median offset is then removed to cancel session ambient drift.
    """
    update_thresh = BG_UPDATE_THRESH[sensor]
    residual = np.empty_like(stream)
    current = background.copy()
    for index in range(stream.shape[0]):
        frame = stream[index]
        delta = frame - current
        if DC_CORRECT:
            delta = delta - np.median(delta)
        residual[index] = delta
        foreground = delta > update_thresh
        current = np.where(foreground, current, (1.0 - BG_ALPHA) * current + BG_ALPHA * frame)
    return residual


# ---------------------------------------------------------------------------
# Segmentation and tracking
# ---------------------------------------------------------------------------
CONNECTIVITY_8 = np.ones((3, 3), dtype=int)


@dataclass
class Blob:
    area: int
    cx: float
    cy: float
    peak: float
    mean: float


def segmentation_threshold(tau: float, frame_index: int) -> float:
    """Segmentation cutoff for one frame: theta_t = tau + gamma_t.

    gamma_t decays exponentially from tau to zero over the first
    BOOTSTRAP_FRAMES frames, keeping segmentation conservative while the
    background model is still maturing.  It is deliberately independent of the
    current frame content so that the cutoff does not rise with occupancy.
    """
    if frame_index < BOOTSTRAP_FRAMES:
        return tau + tau * (BOOTSTRAP_DECAY_RATE ** frame_index)
    return tau


def segment(delta: np.ndarray, threshold: float, min_area: int) -> List[Blob]:
    """Threshold a residual frame and return its connected components."""
    mask = delta > threshold
    if not mask.any():
        return []
    labelled, count = ndimage.label(mask, structure=CONNECTIVITY_8)
    if count == 0:
        return []
    objects = ndimage.find_objects(labelled)
    blobs: List[Blob] = []
    for index, window in enumerate(objects, start=1):
        component = labelled[window] == index
        area = int(component.sum())
        if area < min_area:
            continue
        values = delta[window][component]
        ys, xs = np.nonzero(component)
        blobs.append(
            Blob(
                area=area,
                cx=float(xs.mean() + window[1].start),
                cy=float(ys.mean() + window[0].start),
                peak=float(values.max()),
                mean=float(values.mean()),
            )
        )
    return blobs


class StaticObjectTracker:
    """Nearest-centroid tracker whose only job is to flag persistent, immobile
    heat sources (a lamp, a radiator, a monitor) so they are not counted."""

    def __init__(self, max_dist: float, static_age: int, static_dist: float) -> None:
        self.max_dist = max_dist
        self.static_age = static_age
        self.static_dist = static_dist
        self.tracks: List[Dict[str, float]] = []

    def update(self, blobs: Sequence[Blob]) -> List[bool]:
        """Associate blobs to tracks; return a per-blob 'is a static object' flag."""
        for track in self.tracks:
            track["matched"] = False

        assigned: List[int | None] = [None] * len(blobs)
        for blob_index, blob in enumerate(blobs):
            best_track, best_distance = None, self.max_dist
            for track in self.tracks:
                if track["matched"]:
                    continue
                distance = float(np.hypot(blob.cx - track["cx"], blob.cy - track["cy"]))
                if distance < best_distance:
                    best_track, best_distance = track, distance
            if best_track is not None:
                best_track["matched"] = True
                best_track["age"] += 1
                best_track["travel"] = max(
                    best_track["travel"],
                    float(np.hypot(blob.cx - best_track["ox"], blob.cy - best_track["oy"])),
                )
                best_track["cx"], best_track["cy"] = blob.cx, blob.cy
                best_track["miss"] = 0
                assigned[blob_index] = id(best_track)

        for blob_index, blob in enumerate(blobs):
            if assigned[blob_index] is None:
                track = {
                    "cx": blob.cx, "cy": blob.cy,
                    "ox": blob.cx, "oy": blob.cy,
                    "age": 1, "travel": 0.0, "miss": 0, "matched": True,
                }
                self.tracks.append(track)
                assigned[blob_index] = id(track)

        surviving = []
        for track in self.tracks:
            if not track["matched"]:
                track["miss"] += 1
            if track["miss"] <= 5:
                surviving.append(track)
        self.tracks = surviving

        by_id = {id(track): track for track in self.tracks}
        flags = []
        for track_id in assigned:
            track = by_id.get(track_id)
            if track is None:
                flags.append(False)
                continue
            flags.append(track["age"] >= self.static_age and track["travel"] < self.static_dist)
        return flags


def make_tracker(sensor: str) -> StaticObjectTracker:
    return StaticObjectTracker(
        max_dist=TRACK_MAX_DIST[sensor],
        static_age=TRACK_STATIC_AGE,
        static_dist=TRACK_STATIC_DIST[sensor],
    )


# ---------------------------------------------------------------------------
# Label-free frame features for the classical ML models
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "n_valid_blobs",
    "total_hot_area",
    "largest_blob_area",
    "mean_thermal_contrast",
    "largest_blob_centroid_displacement",
    "largest_blob_abs_area_change",
    "largest_blob_dwell_frames",
    "largest_blob_cumulative_drift",
    "center_hot_ratio",
]


def extract_features(sensor: str, stream: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Compute the shared feature representation for a whole recording.

    The occupancy label is never consulted: blob counts follow from the data
    alone, unlike the earlier pipeline which forced the segmentation to return
    exactly `human_count` blobs.
    """
    min_area = 1 if sensor == "grideye8_8" else 6
    threshold = FEATURE_THRESH[sensor]
    dwell_gate = FEATURE_DWELL_GATE[sensor]
    rows = np.zeros((stream.shape[0], len(FEATURE_NAMES)), dtype=np.float32)
    prev_largest_centroid: tuple[float, float] | None = None
    prev_largest_area = 0.0
    dwell_frames = 0
    anchor_centroid: tuple[float, float] | None = None
    grid = int(SENSORS[sensor]["grid"])
    center_size = max(1, grid // 4)
    y0 = (grid - center_size) // 2
    x0 = (grid - center_size) // 2
    y1 = y0 + center_size
    x1 = x0 + center_size

    for index in range(stream.shape[0]):
        delta = residual[index]
        blobs = segment(delta, threshold, min_area)
        hot_mask = delta > threshold
        total_hot_area = float(hot_mask.sum())
        center_hot = hot_mask[y0:y1, x0:x1]
        center_hot_ratio = float(center_hot.mean()) if center_hot.size else 0.0

        if blobs:
            largest = max(blobs, key=lambda blob: blob.area)
            largest_area = float(largest.area)
            mean_thermal_contrast = float(np.mean([blob.mean for blob in blobs]))
            centroid = (largest.cx, largest.cy)
            if prev_largest_centroid is None:
                centroid_displacement = 0.0
                dwell_frames = 1
                anchor_centroid = centroid
            else:
                centroid_displacement = float(np.hypot(
                    centroid[0] - prev_largest_centroid[0],
                    centroid[1] - prev_largest_centroid[1],
                ))
                if centroid_displacement <= dwell_gate:
                    dwell_frames += 1
                else:
                    dwell_frames = 1
                    anchor_centroid = centroid
            if anchor_centroid is None:
                anchor_centroid = centroid
            cumulative_drift = float(np.hypot(
                centroid[0] - anchor_centroid[0],
                centroid[1] - anchor_centroid[1],
            ))
            area_change = float(abs(largest_area - prev_largest_area))
            prev_largest_centroid = centroid
            prev_largest_area = largest_area
        else:
            largest_area = 0.0
            if hot_mask.any():
                mean_thermal_contrast = float(delta[hot_mask].mean())
            else:
                mean_thermal_contrast = 0.0
            centroid_displacement = 0.0
            area_change = float(prev_largest_area)
            cumulative_drift = 0.0
            dwell_frames = 0
            anchor_centroid = None
            prev_largest_centroid = None
            prev_largest_area = 0.0

        rows[index] = (
            float(len(blobs)),
            total_hot_area,
            largest_area,
            mean_thermal_contrast,
            centroid_displacement,
            area_change,
            float(dwell_frames),
            cumulative_drift,
            center_hot_ratio,
        )
    return rows


# ---------------------------------------------------------------------------
# Prepared dataset container
# ---------------------------------------------------------------------------
@dataclass
class DomainData:
    """Everything derived from one (sensor, domain) pair, already split."""

    sensor: str
    domain: str
    frames: Dict[str, np.ndarray]     # split -> (n, grid, grid) raw temperatures
    residual: Dict[str, np.ndarray]   # split -> (n, grid, grid) background residual
    features: Dict[str, np.ndarray]   # split -> (n, n_features)
    labels: Dict[str, np.ndarray]     # split -> (n,)
    # Full streams kept in recording order, needed by the streaming baseline and
    # leakage-safe temporal window generation.
    stream_frames: Dict[int, np.ndarray]
    stream_residual: Dict[int, np.ndarray]
    stream_features: Dict[int, np.ndarray]


def prepare_domain(sensor: str, domain: str, background: np.ndarray) -> DomainData:
    per_class = load_domain(sensor, domain)
    frames: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    residual: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    features: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    labels: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    streams_frames: Dict[int, np.ndarray] = {}
    streams_residual: Dict[int, np.ndarray] = {}
    streams_features: Dict[int, np.ndarray] = {}

    for label in sorted(per_class):
        stream = per_class[label]
        # CNN consumes the raw frames; only the residual path is filtered.
        cnn_frames = stream
        residual_input = preprocess_residual(sensor, stream)
        stream_residual = background_subtract(sensor, residual_input, background)
        stream_features = extract_features(sensor, stream, stream_residual)
        streams_frames[label] = cnn_frames
        streams_residual[label] = stream_residual
        streams_features[label] = stream_features

        for name, window in SPLITS.items():
            frames[name].append(cnn_frames[window])
            residual[name].append(stream_residual[window])
            features[name].append(stream_features[window])
            labels[name].append(np.full(cnn_frames[window].shape[0], label, dtype=np.int64))

    return DomainData(
        sensor=sensor,
        domain=domain,
        frames={k: np.concatenate(v) for k, v in frames.items()},
        residual={k: np.concatenate(v) for k, v in residual.items()},
        features={k: np.concatenate(v) for k, v in features.items()},
        labels={k: np.concatenate(v) for k, v in labels.items()},
        stream_frames=streams_frames,
        stream_residual=streams_residual,
        stream_features=streams_features,
    )


def split_window(split: str) -> slice:
    return SPLITS[split]


def sliding_windows(array: np.ndarray, window: int = WINDOW_ML) -> np.ndarray:
    """Return contiguous windows along axis 0 without crossing boundaries."""
    if array.shape[0] < window:
        shape = (0, window) + array.shape[1:]
        return np.empty(shape, dtype=array.dtype)
    from numpy.lib.stride_tricks import sliding_window_view

    view = sliding_window_view(array, window_shape=window, axis=0)
    # sliding_window_view places the window axis at the end for axis=0.
    axes = (0, view.ndim - 1) + tuple(range(1, view.ndim - 1))
    return np.transpose(view, axes)


def temporal_labels(array: np.ndarray, window: int = WINDOW_ML) -> np.ndarray:
    """Label each window by its final frame."""
    if array.shape[0] < window:
        return np.empty((0,), dtype=array.dtype)
    return array[window - 1:]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    for true, pred in zip(y_true, y_pred):
        matrix[int(true), int(pred)] += 1
    return matrix


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    matrix = confusion(y_true, y_pred)

    precision, recall, f1 = [], [], []
    for c in range(N_CLASSES):
        tp = matrix[c, c]
        fp = matrix[:, c].sum() - tp
        fn = matrix[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)

    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean(f1)),
        "mae": float(np.abs(y_true - y_pred).mean()),
        "within_one": float((np.abs(y_true - y_pred) <= 1).mean()),
        "per_class_recall": [float(v) for v in recall],
        "per_class_precision": [float(v) for v in precision],
        "per_class_f1": [float(v) for v in f1],
        "confusion": matrix.tolist(),
        "n": int(y_true.size),
    }


def detection_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Occupied / not-occupied performance, i.e. presence detection only."""
    true_occupied = np.asarray(y_true) > 0
    pred_occupied = np.asarray(y_pred) > 0
    tp = int((true_occupied & pred_occupied).sum())
    tn = int((~true_occupied & ~pred_occupied).sum())
    fp = int((~true_occupied & pred_occupied).sum())
    fn = int((true_occupied & ~pred_occupied).sum())
    return {
        "detection_accuracy": float((tp + tn) / max(1, tp + tn + fp + fn)),
        "detection_precision": float(tp / max(1, tp + fp)),
        "detection_recall": float(tp / max(1, tp + fn)),
        "false_alarm_rate": float(fp / max(1, fp + tn)),
    }
