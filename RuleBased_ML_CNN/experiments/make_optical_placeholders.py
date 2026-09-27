"""Generate placeholder optical-camera images for the ground-truth reference figure.

These are stand-ins only. Overwrite each file in latex/Figures/ with the real
camera still of the same scenario, keeping the filename and a 4:3 aspect ratio.

Run:  python -m experiments.make_optical_placeholders
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .make_paper_assets import FIGURE_DIR

PLACEHOLDERS = [
    ("optical_one_person.png", "1 occupant", "clean"),
    ("optical_two_persons.png", "2 occupants", "clean"),
    ("optical_four_persons.png", "4 occupants", "clean"),
    ("optical_four_persons_floodlight.png", "4 occupants", "100 W flood light"),
]


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for filename, occupancy, condition in PLACEHOLDERS:
        fig, ax = plt.subplots(figsize=(4.0, 3.0), dpi=150)
        ax.set_facecolor("#e8e8e4")
        ax.text(0.5, 0.60, "PLACEHOLDER", ha="center", va="center",
                fontsize=13, color="#8a8a84", family="serif", weight="bold")
        ax.text(0.5, 0.42, f"{occupancy} — {condition}", ha="center", va="center",
                fontsize=11, color="#52514e", family="serif")
        ax.text(0.5, 0.26, filename, ha="center", va="center",
                fontsize=7.5, color="#8a8a84", family="monospace")
        for side in ax.spines.values():
            side.set_color("#b9b9b3")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout(pad=0.2)
        fig.savefig(FIGURE_DIR / filename, dpi=150)
        plt.close(fig)
        print(f"wrote {FIGURE_DIR / filename}")


if __name__ == "__main__":
    main()
