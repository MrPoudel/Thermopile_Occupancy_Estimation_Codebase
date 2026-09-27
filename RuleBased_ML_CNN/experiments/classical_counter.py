"""Classical rule-based occupancy counter used as the non-learned baseline.

Pipeline, in order:

  1. Preprocessing            - 3×3 spatial median for HTPA; no temporal
                                smoothing (thermal_lib.preprocess_residual).
  2. Background subtraction   - selective-update per-pixel model calibrated on
                                the empty clean room (thermal_lib).
  3. Thresholding             - theta_t = tau + gamma_t, with tau tuned on the
                                validation block and gamma_t a bootstrap term
                                that decays over the first 50 frames.
  4. Segmentation             - 8-connected components, blobs below `min_area`
                                discarded as sensor noise.
  5. Tracking                 - nearest-centroid tracks; a blob belonging to a
                                long-lived track that has barely moved is a
                                static hot object (the 100 W flood light) and
                                is removed before counting.
  6. Counting                 - each surviving blob contributes
                                round(area / area_per_person) occupants, so a
                                merged two-person blob is not undercounted.

tau, min_area and area_per_person are selected on the validation block of the
training domain by macro-F1.  Test blocks are never used for tuning.

Run standalone:  python -m experiments.classical_counter
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import thermal_lib as tl


MAX_COUNT = tl.N_CLASSES - 1

GRIDS = {
    "grideye8_8": {
        "tau": [0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5],
        "min_area": [1, 2, 3],
        "area_per_person": [2, 3, 4, 5, 6, 8, 10, 12],
    },
    "htpa32_32": {
        "tau": [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        "min_area": [4, 8, 16],
        "area_per_person": [20, 30, 40, 55, 70, 90, 120, 160],
    },
}


@dataclass(frozen=True)
class ClassicalParams:
    tau: float
    min_area: int
    area_per_person: float
    reject_static: bool = True


# ---------------------------------------------------------------------------
# Streaming front end
# ---------------------------------------------------------------------------
def _run_stream(sensor: str, stream: np.ndarray, tau: float,
                min_area: int) -> Tuple[List[List[int]], List[List[int]]]:
    """Segment and track one residual recording in time order.

    Returns two per-frame lists of blob areas: with static objects rejected,
    and without rejection (used for the tracking ablation).
    """
    tracker = tl.make_tracker(sensor)
    kept: List[List[int]] = []
    raw: List[List[int]] = []
    for index in range(stream.shape[0]):
        threshold = tl.segmentation_threshold(tau, index)
        blobs = tl.segment(stream[index], threshold, min_area)
        flags = tracker.update(blobs)
        raw.append([blob.area for blob in blobs])
        kept.append([blob.area for blob, is_static in zip(blobs, flags) if not is_static])
    return kept, raw


class StreamCache:
    """Segmentation is the expensive part and does not depend on
    `area_per_person`, so each (sensor, domain, tau, min_area) pass is reused
    across every counting rule and every training configuration."""

    def __init__(self) -> None:
        self._store: Dict[tuple, Dict[int, Tuple[List, List]]] = {}

    def get(self, sensor: str, domain: str, streams: Dict[int, np.ndarray],
            tau: float, min_area: int) -> Dict[int, Tuple[List, List]]:
        key = (sensor, domain, tau, min_area)
        if key not in self._store:
            self._store[key] = {
                label: _run_stream(sensor, streams[label], tau, min_area)
                for label in sorted(streams)
            }
        return self._store[key]


def _areas_for_split(passes: Dict[int, Tuple[List, List]], split: str,
                     reject_static: bool, start_offset: int = 0) -> List[List[int]]:
    window = tl.SPLITS[split]
    which = 0 if reject_static else 1
    areas: List[List[int]] = []
    for label in sorted(passes):
        session = passes[label][which][window]
        areas.extend(session[start_offset:])
    return areas


def _count(areas: Sequence[int], area_per_person: float) -> int:
    total = 0
    for area in areas:
        total += max(1, int(round(area / area_per_person)))
    return min(total, MAX_COUNT)


def predict_from_areas(areas: Sequence[Sequence[int]], area_per_person: float) -> np.ndarray:
    return np.asarray([_count(frame, area_per_person) for frame in areas], dtype=np.int64)


# ---------------------------------------------------------------------------
# Tuning and evaluation
# ---------------------------------------------------------------------------
def tune(sensor: str, domains: Dict[str, tl.DomainData], train_domains: Sequence[str],
         cache: StreamCache, reject_static: bool = True) -> ClassicalParams:
    """Grid-search tau, min_area and area_per_person on the validation blocks
    of `train_domains`, maximising macro-F1."""
    grid = GRIDS[sensor]
    best_params, best_score = None, -1.0

    for tau in grid["tau"]:
        for min_area in grid["min_area"]:
            areas, truth = [], []
            for domain in train_domains:
                passes = cache.get(sensor, domain, domains[domain].stream_residual, tau, min_area)
                areas.extend(_areas_for_split(passes, "val", reject_static))
                truth.append(domains[domain].labels["val"])
            y_true = np.concatenate(truth)

            for area_per_person in grid["area_per_person"]:
                y_pred = predict_from_areas(areas, area_per_person)
                score = tl.metrics(y_true, y_pred)["macro_f1"]
                if score > best_score:
                    best_score = score
                    best_params = ClassicalParams(tau, min_area, area_per_person, reject_static)

    assert best_params is not None
    return best_params


def evaluate(sensor: str, domain_data: tl.DomainData, params: ClassicalParams,
             cache: StreamCache, split: str = "test", start_offset: int = 0) -> Dict[str, object]:
    passes = cache.get(sensor, domain_data.domain, domain_data.stream_residual,
                       params.tau, params.min_area)
    areas = _areas_for_split(passes, split, params.reject_static, start_offset=start_offset)
    y_pred = predict_from_areas(areas, params.area_per_person)
    if start_offset:
        y_true_parts = []
        window = tl.SPLITS[split]
        for label in sorted(domain_data.stream_residual):
            length = domain_data.stream_residual[label][window].shape[0]
            y_true_parts.append(np.full(max(0, length - start_offset), label, dtype=np.int64))
        y_true = np.concatenate(y_true_parts)
    else:
        y_true = domain_data.labels[split]
    result = tl.metrics(y_true, y_pred)
    result.update(tl.detection_metrics(y_true, y_pred))
    result["params"] = asdict(params)
    return result


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-based thermal occupancy counter")
    parser.add_argument("--sensor", choices=sorted(tl.SENSORS), default=None)
    args = parser.parse_args()

    sensors = [args.sensor] if args.sensor else list(tl.SENSORS)
    cache = StreamCache()
    report: Dict[str, object] = {}

    for sensor in sensors:
        background = tl.calibrate_background(sensor)
        domains = {d: tl.prepare_domain(sensor, d, background) for d in tl.DOMAINS}
        report[sensor] = {}

        for train_domain in tl.DOMAINS:
            params = tune(sensor, domains, [train_domain], cache)
            for test_domain in tl.DOMAINS:
                result = evaluate(sensor, domains[test_domain], params, cache)
                tag = f"train_{tl.DOMAIN_LABEL[train_domain]}__test_{tl.DOMAIN_LABEL[test_domain]}"
                report[sensor][tag] = result
                print(f"{sensor:12s} {tag:38s} "
                      f"acc={result['accuracy']:.3f} f1={result['macro_f1']:.3f} "
                      f"mae={result['mae']:.3f} det={result['detection_accuracy']:.3f}")

    tl.OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = tl.OUTPUT_ROOT / "classical_baseline.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
