"""Sync generated result tables into latex/template.tex.

Primary mode replaces the legacy results-table block (old fixed labels) with
the full generated table bundle so new labels do not need placeholders.

Fallback mode does per-label replacement for unchanged legacy workflows.

Run: python -m experiments.sync_tables_into_paper
"""

from __future__ import annotations

import re
from pathlib import Path

from . import thermal_lib as tl

PAPER = tl.PROJECT_ROOT.parent / "latex" / "template.tex"
GENERATED = tl.OUTPUT_ROOT / "generated_tables.tex"
GENERATED_IN_DOMAIN = tl.OUTPUT_ROOT / "generated_tables_in_domain.tex"
GENERATED_CROSS_DOMAIN = tl.OUTPUT_ROOT / "generated_tables_cross_domain.tex"
GENERATED_MIXED_DOMAIN = tl.OUTPUT_ROOT / "generated_tables_mixed_domain.tex"
GENERATED_DEGRADATION_RECOVERY = tl.OUTPUT_ROOT / "generated_tables_degradation_recovery.tex"

TABLE_RE = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.S)
LABEL_RE = re.compile(r"\\label\{(.+?)\}")
START_MARKER = "% BEGIN_GENERATED_RESULTS_TABLES"
END_MARKER = "% END_GENERATED_RESULTS_TABLES"
SECTION_MARKERS = {
    "in_domain": ("% BEGIN_GENERATED_IN_DOMAIN_TABLES", "% END_GENERATED_IN_DOMAIN_TABLES"),
    "cross_domain": ("% BEGIN_GENERATED_CROSS_DOMAIN_TABLES", "% END_GENERATED_CROSS_DOMAIN_TABLES"),
    "mixed_domain": ("% BEGIN_GENERATED_MIXED_DOMAIN_TABLES", "% END_GENERATED_MIXED_DOMAIN_TABLES"),
    "degradation_recovery": (
        "% BEGIN_GENERATED_DEGRADATION_RECOVERY_TABLES",
        "% END_GENERATED_DEGRADATION_RECOVERY_TABLES",
    ),
}
LEGACY_LABELS = {
    "tab:matrix",
    "tab:degradation",
    "tab:tracking_ablation",
    "tab:detection_vs_counting",
}


def index_tables(text: str) -> dict[str, str]:
    found = {}
    for match in TABLE_RE.finditer(text):
        label = LABEL_RE.search(match.group(0))
        if label:
            found[label.group(1)] = match.group(0)
    return found


def main() -> None:
    paper = PAPER.read_text()
    generated = GENERATED.read_text().strip()
    fresh = index_tables(generated)

    section_payloads = {
        "in_domain": GENERATED_IN_DOMAIN.read_text().strip() if GENERATED_IN_DOMAIN.exists() else "",
        "cross_domain": GENERATED_CROSS_DOMAIN.read_text().strip() if GENERATED_CROSS_DOMAIN.exists() else "",
        "mixed_domain": GENERATED_MIXED_DOMAIN.read_text().strip() if GENERATED_MIXED_DOMAIN.exists() else "",
        "degradation_recovery": (
            GENERATED_DEGRADATION_RECOVERY.read_text().strip() if GENERATED_DEGRADATION_RECOVERY.exists() else ""
        ),
    }

    updated_any_section = False
    for key, (start_marker, end_marker) in SECTION_MARKERS.items():
        payload = section_payloads.get(key, "")
        if not payload:
            continue

        start_idx = paper.find(start_marker)
        end_idx = paper.find(end_marker)
        if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
            continue

        start_line_end = paper.find("\n", start_idx)
        if start_line_end == -1:
            start_line_end = start_idx + len(start_marker)
        else:
            start_line_end += 1

        paper = paper[:start_line_end] + payload + "\n" + paper[end_idx:]
        updated_any_section = True

    if updated_any_section:
        PAPER.write_text(paper)
        print(f"{PAPER}: updated section-specific generated table blocks")
        return

    start_idx = paper.find(START_MARKER)
    end_idx = paper.find(END_MARKER)
    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        start_line_end = paper.find("\n", start_idx)
        if start_line_end == -1:
            start_line_end = start_idx + len(START_MARKER)
        else:
            start_line_end += 1
        paper = (
            paper[:start_line_end]
            + generated
            + "\n"
            + paper[end_idx:]
        )
        PAPER.write_text(paper)
        print(f"{PAPER}: updated generated results-table block")
        return

    # Preferred path: replace the contiguous legacy block with the complete
    # generated table section.
    legacy_spans = []
    for match in TABLE_RE.finditer(paper):
        label = LABEL_RE.search(match.group(0))
        if label and label.group(1) in LEGACY_LABELS:
            legacy_spans.append((match.start(), match.end(), label.group(1)))

    if legacy_spans:
        start = min(span[0] for span in legacy_spans)
        end = max(span[1] for span in legacy_spans)
        paper = paper[:start] + generated + "\n" + paper[end:]
        PAPER.write_text(paper)
        print(f"{PAPER}: replaced legacy results-table block with generated tables")
        return

    present = index_tables(paper)
    changed, unchanged, missing = [], [], []

    for label, block in fresh.items():
        if label not in present:
            missing.append(label)
            continue
        if present[label] == block:
            unchanged.append(label)
            continue

        def substitute(match: re.Match, block: str = block, label: str = label) -> str:
            found = LABEL_RE.search(match.group(0))
            return block if found and found.group(1) == label else match.group(0)

        paper = TABLE_RE.sub(substitute, paper)
        changed.append(label)

    if not changed and missing:
        paper += "\n\n" + generated + "\n"
        PAPER.write_text(paper)
        print(f"{PAPER}: appended generated tables (no matching labels found)")
        return

    PAPER.write_text(paper)
    print(f"{PAPER}: {len(changed)} updated, {len(unchanged)} already current, "
          f"{len(missing)} absent")
    for label in changed:
        print(f"  updated  {label}")
    for label in missing:
        print(f"  ABSENT   {label}  (insert manually)")


if __name__ == "__main__":
    main()
