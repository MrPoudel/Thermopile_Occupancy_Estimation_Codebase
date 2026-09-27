"""Generate specification-aligned LaTeX result tables from results_matrix.json.

Run: python -m experiments.make_paper_assets
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import thermal_lib as tl
from .run_experiments import METHOD_LABEL, METHODS

RESULTS_PATH = tl.OUTPUT_ROOT / "results_matrix.json"
_MANUSCRIPT_FIGURE_DIR = tl.PROJECT_ROOT.parent / "latex" / "Figures"
FIGURE_DIR = (
    _MANUSCRIPT_FIGURE_DIR if _MANUSCRIPT_FIGURE_DIR.parent.is_dir() else tl.OUTPUT_ROOT / "figures"
)
TEX_PATH = tl.OUTPUT_ROOT / "generated_tables.tex"
TEX_IN_DOMAIN_PATH = tl.OUTPUT_ROOT / "generated_tables_in_domain.tex"
TEX_CROSS_DOMAIN_PATH = tl.OUTPUT_ROOT / "generated_tables_cross_domain.tex"
TEX_MIXED_DOMAIN_PATH = tl.OUTPUT_ROOT / "generated_tables_mixed_domain.tex"
TEX_DEGRADATION_RECOVERY_PATH = tl.OUTPUT_ROOT / "generated_tables_degradation_recovery.tex"

# Shared style constants also imported by make_sample_frames.
INK = "#0b0b0b"
MUTED = "#52514e"

ML_METHODS = ("logistic_regression", "svm", "random_forest", "cnn")

CONFUSION_FIG_PATH = FIGURE_DIR / "results_confusion.png"
DEGRADATION_RECOVERY_FIG_PATH = FIGURE_DIR / "results_degradation_recovery_bars.png"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.color": INK,
})


def load() -> Dict:
    return json.loads(RESULTS_PATH.read_text())


def cell(results: Dict, sensor: str, method: str, config: str, test: str) -> Dict:
    return results["sensors"][sensor]["cells"][method][f"{config}->{test}"]


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}"


def fmt_f1(value: float) -> str:
    return f"{value * 100:.1f}"


def fmt_mae(value: float) -> str:
    return f"{value:.3f}"


def tex_sensor(sensor: str) -> str:
    return str(tl.SENSORS[sensor]["label"]).replace("x", r"$\times$")


def metrics_row(results: Dict, sensor: str, method: str, config: str, test: str) -> List[str]:
    data = cell(results, sensor, method, config, test)
    return [fmt_pct(data["accuracy"]), fmt_f1(data["macro_f1"]), fmt_mae(data["mae"])]


def table_single_condition(results: Dict, sensor: str, config: str, test: str,
                           label: str, caption: str, table_pos: str = "H") -> str:
    lines = [
        rf"\begin{{table}}[{table_pos}]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \textbf{MAE (persons)} \\",
        r"\midrule",
    ]
    for method in METHODS:
        vals = metrics_row(results, sensor, method, config, test)
        lines.append(" & ".join([METHOD_LABEL[method], *vals]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def table_mixed(results: Dict, sensor: str, label: str, caption: str, table_pos: str = "H") -> str:
    lines = [
        rf"\begin{{table}}[{table_pos}]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{l l c c c}",
        r"\toprule",
        r"\textbf{Test condition} & \textbf{Method} & \textbf{Accuracy (\%)} & \textbf{Macro-F1 (\%)} & \textbf{MAE (persons)} \\",
        r"\midrule",
    ]
    for test in ("clean", "interference"):
        for idx, method in enumerate(METHODS):
            vals = metrics_row(results, sensor, method, "mixed", test)
            left = test.capitalize() if idx == 0 else ""
            lines.append(" & ".join([left, METHOD_LABEL[method], *vals]) + r" \\")
        if test == "clean":
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def table_degradation(results: Dict, table_pos: str = "H") -> str:
    lines = [
        rf"\begin{{table}}[{table_pos}]",
        r"\centering",
        r"\caption{Cross-domain degradation for clean$\rightarrow$interference using the definitions in the protocol: $\Delta F1 = F1_{C\rightarrow C} - F1_{C\rightarrow I}$ and $\Delta MAE = MAE_{C\rightarrow I} - MAE_{C\rightarrow C}$.}",
        r"\label{tab:degradation}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c}",
        r"\toprule",
        r"\textbf{Sensor} & \textbf{Method} & \textbf{C$\rightarrow$C F1 (\%)} & \textbf{C$\rightarrow$I F1 (\%)} & \textbf{$\Delta$F1 (pp)} & \textbf{C$\rightarrow$C MAE} & \textbf{C$\rightarrow$I MAE} & \textbf{$\Delta$MAE} \\",
        r"\midrule",
    ]
    sensors = list(results["sensors"]) 
    for sensor in sensors:
        for idx, method in enumerate(METHODS):
            cc = cell(results, sensor, method, "clean", "clean")
            ci = cell(results, sensor, method, "clean", "interference")
            delta_f1 = (cc["macro_f1"] - ci["macro_f1"]) * 100.0
            delta_mae = ci["mae"] - cc["mae"]
            left = tex_sensor(sensor) if idx == 0 else ""
            lines.append(" & ".join([
                left,
                METHOD_LABEL[method],
                fmt_f1(cc["macro_f1"]),
                fmt_f1(ci["macro_f1"]),
                f"{delta_f1:.1f}",
                fmt_mae(cc["mae"]),
                fmt_mae(ci["mae"]),
                f"{delta_mae:.3f}",
            ]) + r" \\")
        if sensor != sensors[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def table_recovery(results: Dict, table_pos: str = "H") -> str:
    lines = [
        rf"\begin{{table}}[{table_pos}]",
        r"\centering",
        r"\caption{Mixed-domain recovery on the clean$\rightarrow$interference Macro-F1 loss. Rule-based is excluded because it has no trainable mixed-domain model.}",
        r"\label{tab:recovery}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c}",
        r"\toprule",
        r"\textbf{Sensor} & \textbf{Method} & \textbf{C$\rightarrow$C F1 (\%)} & \textbf{C$\rightarrow$I F1 (\%)} & \textbf{Mixed F1 (\%)} & \textbf{Recovery (\%)} \\",
        r"\midrule",
    ]
    sensors = list(results["sensors"])
    for sensor in sensors:
        for idx, method in enumerate(ML_METHODS):
            cc = cell(results, sensor, method, "clean", "clean")
            ci = cell(results, sensor, method, "clean", "interference")
            mixed = cell(results, sensor, method, "mixed", "interference")
            denom = cc["macro_f1"] - ci["macro_f1"]
            recovery = None if abs(denom) < 1e-9 else ((mixed["macro_f1"] - ci["macro_f1"]) / denom) * 100.0
            left = tex_sensor(sensor) if idx == 0 else ""
            lines.append(" & ".join([
                left,
                METHOD_LABEL[method],
                fmt_f1(cc["macro_f1"]),
                fmt_f1(ci["macro_f1"]),
                fmt_f1(mixed["macro_f1"]),
                "--" if recovery is None else f"{recovery:.1f}",
            ]) + r" \\")
        if sensor != sensors[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    return "\n".join(lines)


def _row_normalized_percent(confusion: List[List[int]]) -> np.ndarray:
    matrix = np.asarray(confusion, dtype=float)
    row_sum = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix * 100.0, row_sum, where=row_sum > 0)


def make_confusion_triptych_figure(results: Dict) -> None:
    sensors = ["grideye8_8", "htpa32_32"]

    # Best in-domain panel from actual measured results.
    best_in_domain = None
    for sensor in sensors:
        for method in METHODS:
            for config in ("clean", "interference"):
                test = config
                d = cell(results, sensor, method, config, test)
                score = float(d["macro_f1"])
                if best_in_domain is None or score > best_in_domain["score"]:
                    best_in_domain = {
                        "sensor": sensor,
                        "method": method,
                        "config": config,
                        "test": test,
                        "score": score,
                        "acc": float(d["accuracy"]),
                        "confusion": np.asarray(d["confusion"], dtype=float),
                    }

    # Collapse case: weakest clean->interference learned model.
    collapse = None
    for sensor in sensors:
        for method in ML_METHODS:
            d = cell(results, sensor, method, "clean", "interference")
            score = float(d["macro_f1"])
            if collapse is None or score < collapse["score"]:
                collapse = {
                    "sensor": sensor,
                    "method": method,
                    "score": score,
                    "acc": float(d["accuracy"]),
                    "confusion": np.asarray(d["confusion"], dtype=float),
                }

    # Recovery case: best mixed-domain recovery from Grid-EYE for cross-sensor balance.
    recovery = None
    recovery_sensor = "grideye8_8"
    for method in ML_METHODS:
        clean_clean = float(cell(results, recovery_sensor, method, "clean", "clean")["macro_f1"])
        clean_interference = float(cell(results, recovery_sensor, method, "clean", "interference")["macro_f1"])
        mixed_interference_data = cell(results, recovery_sensor, method, "mixed", "interference")
        mixed_interference = float(mixed_interference_data["macro_f1"])
        denom = clean_clean - clean_interference
        if abs(denom) < 1e-9:
            continue
        recovery_pct = ((mixed_interference - clean_interference) / denom) * 100.0
        if recovery is None or recovery_pct > recovery["recovery_pct"]:
            recovery = {
                "sensor": recovery_sensor,
                "method": method,
                "score": mixed_interference,
                "acc": float(mixed_interference_data["accuracy"]),
                "recovery_pct": recovery_pct,
                "confusion": np.asarray(mixed_interference_data["confusion"], dtype=float),
            }

    row_total = int(best_in_domain["confusion"][0].sum())

    sensor_label = {
        "grideye8_8": "Grid-EYE 8x8",
        "htpa32_32": "HTPA 32x32",
    }

    panels = [
        (
            best_in_domain["confusion"],
            f"Best in-domain\n{METHOD_LABEL[best_in_domain['method']]}, {sensor_label[best_in_domain['sensor']]}\n"
            f"{best_in_domain['config']}->{best_in_domain['test']}, "
            f"{best_in_domain['score'] * 100:.1f}% F1, {best_in_domain['acc'] * 100:.1f}% acc",
        ),
        (
            collapse["confusion"],
            f"Cross-domain collapse\n{METHOD_LABEL[collapse['method']]}, {sensor_label[collapse['sensor']]}\n"
            f"clean->interference, {collapse['score'] * 100:.1f}% F1, {collapse['acc'] * 100:.1f}% acc",
        ),
        (
            recovery["confusion"],
            f"Mixed-domain recovery\n{METHOD_LABEL[recovery['method']]}, {sensor_label[recovery['sensor']]}\n"
            f"mixed->interference, {recovery['score'] * 100:.1f}% F1, {recovery['acc'] * 100:.1f}% acc",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.8), constrained_layout=True)
    for idx, (matrix, title) in enumerate(panels):
        ax = axes[idx]
        ax.imshow(matrix, vmin=0, vmax=float(row_total), cmap="Blues")
        ax.set_title(title)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(["0", "1", "2", "3", "4"])
        ax.set_yticklabels(["0", "1", "2", "3", "4"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        for r in range(5):
            for c in range(5):
                value = float(np.rint(matrix[r, c]))
                text_color = "white" if value >= 0.60 * row_total else "#1f1f1f"
                ax.text(c, r, f"{value:.0f}", ha="center", va="center", fontsize=10, color=text_color)

    fig.savefig(CONFUSION_FIG_PATH)
    plt.close(fig)
    print(f"wrote {CONFUSION_FIG_PATH}")


def make_degradation_recovery_bar_figure(results: Dict) -> None:
    sensors = ["grideye8_8", "htpa32_32"]
    sensor_labels = ["Grid-EYE 8x8", "HTPA 32x32"]
    sensor_colors = ["#c8402d", "#2458a6"]

    methods_all = list(METHODS)
    method_labels_all = [METHOD_LABEL[m] for m in methods_all]

    # Left panel: clean->interference F1 degradation (all methods).
    degradation = {
        sensor: [
            (cell(results, sensor, method, "clean", "clean")["macro_f1"]
             - cell(results, sensor, method, "clean", "interference")["macro_f1"]) * 100.0
            for method in methods_all
        ]
        for sensor in sensors
    }

    # Right panel: mixed-domain recovery over clean->interference loss (ML methods only).
    methods_ml = list(ML_METHODS)
    method_labels_ml = [METHOD_LABEL[m] for m in methods_ml]
    recovery = {sensor: [] for sensor in sensors}
    for sensor in sensors:
        for method in methods_ml:
            cc = cell(results, sensor, method, "clean", "clean")["macro_f1"]
            ci = cell(results, sensor, method, "clean", "interference")["macro_f1"]
            mixed = cell(results, sensor, method, "mixed", "interference")["macro_f1"]
            denom = cc - ci
            value = np.nan if abs(denom) < 1e-9 else ((mixed - ci) / denom) * 100.0
            recovery[sensor].append(value)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.2), constrained_layout=True)

    # Consistent grouped-bar geometry.
    width = 0.34

    # Panel A: degradation.
    ax = axes[0]
    x = np.arange(len(methods_all), dtype=float)
    for s_idx, sensor in enumerate(sensors):
        offset = (s_idx - 0.5) * width
        vals = np.asarray(degradation[sensor], dtype=float)
        bars = ax.bar(x + offset, vals, width=width, color=sensor_colors[s_idx], label=sensor_labels[s_idx])
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
            )
    ax.set_title("Cross-domain degradation")
    ax.set_ylabel(r"$\Delta$F1 (pp), clean$\rightarrow$interference")
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels_all, rotation=22, ha="right")
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), fontsize=7)

    # Panel B: recovery.
    ax = axes[1]
    x = np.arange(len(methods_ml), dtype=float)
    for s_idx, sensor in enumerate(sensors):
        offset = (s_idx - 0.5) * width
        vals = np.asarray(recovery[sensor], dtype=float)
        bars = ax.bar(x + offset, vals, width=width, color=sensor_colors[s_idx], label=sensor_labels[s_idx])
        for bar, val in zip(bars, vals):
            if np.isnan(val):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
            )
    ax.axhline(100.0, color=MUTED, linestyle="--", linewidth=0.9)
    ax.set_title("Mixed-domain recovery")
    ax.set_ylabel(r"Recovery (\%)")
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels_ml, rotation=22, ha="right")
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.02), fontsize=7)

    fig.savefig(DEGRADATION_RECOVERY_FIG_PATH)
    plt.close(fig)
    print(f"wrote {DEGRADATION_RECOVERY_FIG_PATH}")


def main() -> None:
    results = load()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    make_confusion_triptych_figure(results)
    make_degradation_recovery_bar_figure(results)

    in_domain_parts = [
        table_single_condition(
            results,
            "grideye8_8",
            "clean",
            "clean",
            "tab:in_domain_clean_grideye",
            "In-domain clean$\\rightarrow$clean results for Grid-EYE 8$\\times$8.",
            table_pos="H",
        ),
        table_single_condition(
            results,
            "htpa32_32",
            "clean",
            "clean",
            "tab:in_domain_clean_htpa",
            "In-domain clean$\\rightarrow$clean results for HTPA 32$\\times$32.",
            table_pos="H",
        ),
        table_single_condition(
            results,
            "grideye8_8",
            "interference",
            "interference",
            "tab:in_domain_interference_grideye",
            "In-domain interference$\\rightarrow$interference results for Grid-EYE 8$\\times$8.",
        ),
        table_single_condition(
            results,
            "htpa32_32",
            "interference",
            "interference",
            "tab:in_domain_interference_htpa",
            "In-domain interference$\\rightarrow$interference results for HTPA 32$\\times$32.",
        ),
    ]

    cross_domain_parts = [
        table_single_condition(
            results,
            "grideye8_8",
            "clean",
            "interference",
            "tab:cross_domain_grideye_c2i",
            "Cross-domain clean$\\rightarrow$interference results for Grid-EYE 8$\\times$8.",
            table_pos="H",
        ),
        table_single_condition(
            results,
            "grideye8_8",
            "interference",
            "clean",
            "tab:cross_domain_grideye_i2c",
            "Cross-domain interference$\\rightarrow$clean results for Grid-EYE 8$\\times$8.",
        ),
        table_single_condition(
            results,
            "htpa32_32",
            "clean",
            "interference",
            "tab:cross_domain_htpa_c2i",
            "Cross-domain clean$\\rightarrow$interference results for HTPA 32$\\times$32.",
            table_pos="H",
        ),
        table_single_condition(
            results,
            "htpa32_32",
            "interference",
            "clean",
            "tab:cross_domain_htpa_i2c",
            "Cross-domain interference$\\rightarrow$clean results for HTPA 32$\\times$32.",
        ),
    ]

    mixed_domain_parts = [
        table_mixed(
            results,
            "grideye8_8",
            "tab:mixed_grideye",
            "Mixed-domain training results for Grid-EYE 8$\\times$8, reported separately on clean and interference test blocks.",
            table_pos="H",
        ),
        table_mixed(
            results,
            "htpa32_32",
            "tab:mixed_htpa",
            "Mixed-domain training results for HTPA 32$\\times$32, reported separately on clean and interference test blocks.",
            table_pos="H",
        ),
    ]

    degradation_recovery_parts = [
        table_degradation(results, table_pos="H"),
        table_recovery(results, table_pos="H"),
    ]

    parts = [
        "% Generated by experiments/make_paper_assets.py -- do not edit by hand.",
        "",
        *in_domain_parts,
        *cross_domain_parts,
        *mixed_domain_parts,
        *degradation_recovery_parts,
    ]

    TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEX_PATH.write_text("\n".join(parts))
    print(f"wrote {TEX_PATH}")

    TEX_IN_DOMAIN_PATH.write_text(
        "% Generated by experiments/make_paper_assets.py -- do not edit by hand.\n\n"
        + "\n".join(in_domain_parts)
    )
    print(f"wrote {TEX_IN_DOMAIN_PATH}")

    TEX_CROSS_DOMAIN_PATH.write_text(
        "% Generated by experiments/make_paper_assets.py -- do not edit by hand.\n\n"
        + "\n".join(cross_domain_parts)
    )
    print(f"wrote {TEX_CROSS_DOMAIN_PATH}")

    TEX_MIXED_DOMAIN_PATH.write_text(
        "% Generated by experiments/make_paper_assets.py -- do not edit by hand.\n\n"
        + "\n".join(mixed_domain_parts)
    )
    print(f"wrote {TEX_MIXED_DOMAIN_PATH}")

    TEX_DEGRADATION_RECOVERY_PATH.write_text(
        "% Generated by experiments/make_paper_assets.py -- do not edit by hand.\n\n"
        + "\n".join(degradation_recovery_parts)
    )
    print(f"wrote {TEX_DEGRADATION_RECOVERY_PATH}")


if __name__ == "__main__":
    main()
