#!/usr/bin/env bash
# Rebuild benchmark artifacts and manuscript assets.
#
#   ./run_all.sh              full run: trains everything (classical + ML + CNN),
#                             then assets, diagrams and PDF.  Hours.
#   ./run_all.sh --classical  rule-based only: tune on validation, evaluate,
#                             update its cells in results_matrix.json.  Seconds.
#   ./run_all.sh --ml         feature ML only: train, evaluate, update its cells.
#   ./run_all.sh --cnn        temporal CNN only: train, evaluate, update its cells.
#                             SLOW (hours) -- the CNN is normally left alone.
#   ./run_all.sh --tests      no training at all: score the stored rule-based
#                             parameters and the saved ML/CNN models, regenerate
#                             the PNGs and tables, sync them into template.tex
#                             and rebuild the PDF.
#
# Options may be combined, e.g.  ./run_all.sh --classical --ml
# Extra flags:
#   --export-splits   also write ML split CSVs and CNN split NPZs
#   --no-pdf          skip the LaTeX build
#
# Every stage writes only its own method cells into
# RuleBased_ML_CNN/results/results_matrix.json, so running one stage never
# discards the results of the others.  In particular --classical and --ml leave
# the CNN cells and the saved CNN weights untouched.
#
# Steps 4-6 (syncing tables into the manuscript, exporting PlantUML diagrams,
# compiling the PDF) are only relevant if this package sits next to the paper's
# "latex" source folder; they are skipped automatically when that folder is
# absent, which is the normal case for this standalone code+data release.
#
set -euo pipefail
cd "$(dirname "$0")"

START_NS=$(date +%s%N)

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$1"; }
note() { printf '    %s\n' "$1"; }
fmt_duration_ns() {
  local total_ns="$1"
  local total_s=$(( total_ns / 1000000000 ))
  local rem_ns=$(( total_ns % 1000000000 ))
  local hours=$(( total_s / 3600 ))
  local mins=$(( (total_s % 3600) / 60 ))
  local secs=$(( total_s % 60 ))
  local dec=$(( rem_ns / 100000000 ))
  if [[ "$hours" -gt 0 ]]; then
    printf '%02d:%02d:%02d.%01d' "$hours" "$mins" "$secs" "$dec"
  else
    printf '%02d:%02d.%01d' "$mins" "$secs" "$dec"
  fi
}

RUN_CLASSICAL=false
RUN_ML=false
RUN_CNN=false
RUN_TESTS=false
EXPORT_SPLITS=false
BUILD_PDF=true
SELECTED=false

for arg in "$@"; do
  case "$arg" in
    --classical)     RUN_CLASSICAL=true; SELECTED=true ;;
    --ml)            RUN_ML=true;        SELECTED=true ;;
    --cnn)           RUN_CNN=true;       SELECTED=true ;;
    --tests)         RUN_TESTS=true;     SELECTED=true ;;
    --assets)        RUN_TESTS=true;     SELECTED=true ;;   # backwards-compatible alias
    --export-splits) EXPORT_SPLITS=true ;;
    --no-pdf)        BUILD_PDF=false ;;
    -h|--help)
      awk 'NR>1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"
      exit 0
      ;;
    *)
      printf 'Unknown option: %s\n' "$arg" >&2
      printf 'Try: %s --help\n' "$0" >&2
      exit 2
      ;;
  esac
done

# No stage flag given -> full run (train everything).
FULL_RUN=false
if [[ "$SELECTED" == false ]]; then
  FULL_RUN=true
  RUN_CLASSICAL=true
  RUN_ML=true
  RUN_CNN=true
fi

# Confirm anything that retrains the CNN, because that is the expensive part.
if [[ "$RUN_CNN" == true ]]; then
  printf '\n\033[1;33m⚠️  WARNING: this run retrains the temporal 3D CNN (approximately 5-6 hours).\033[0m\n'
  printf '\033[1;33m   To keep the existing CNN models, use --classical / --ml / --tests instead.\033[0m\n\n'
  printf 'Do you really want to retrain the CNN? (y/N): '
  read -r response
  if [[ ! "$response" =~ ^[Yy]$ ]]; then
    printf '\n\033[1;32mAborted.\033[0m\n'
    exit 0
  fi
  printf '\n\033[1;32mProceeding...\033[0m\n'
fi

run_stage() {
  local stage="$1"
  if [[ "$EXPORT_SPLITS" == true ]]; then
    ( cd RuleBased_ML_CNN && EXP_EXPORT_SPLITS_CSV=1 python3 -m experiments.run_experiments --stage "$stage" )
  else
    ( cd RuleBased_ML_CNN && python3 -m experiments.run_experiments --stage "$stage" )
  fi
}

HAVE_LATEX=false
if [[ -f "latex/template.tex" ]]; then
  HAVE_LATEX=true
fi

step "1/6  Locating input datasets"
note "input root  : RuleBased_ML_CNN/data"
note "domains     : grideye8_8_{normal,interference}, htpa32_32_{normal,interference}"
note "protocol    : 1800 frames/class at 10 Hz; train 0-90 s, val 95-115 s, test 120-180 s"
note "test targets: all methods scored on frames 16-600 (585/class)"

step "2/6  Running experiment stages"
if [[ "$FULL_RUN" == true ]]; then
  note "stage: all (classical + ML + CNN, with training)"
  run_stage all
else
  [[ "$RUN_CLASSICAL" == true ]] && { note "stage: classical (tune on validation + evaluate)"; run_stage classical; }
  [[ "$RUN_ML"        == true ]] && { note "stage: ml (train + evaluate)";                     run_stage ml; }
  [[ "$RUN_CNN"       == true ]] && { note "stage: cnn (train + evaluate)";                    run_stage cnn; }
  [[ "$RUN_TESTS"     == true ]] && { note "stage: tests (score saved models, no training)";   run_stage tests; }
fi
note "results matrix: RuleBased_ML_CNN/results/results_matrix.json"

step "3/6  Generating result tables and figures"
note "tables: RuleBased_ML_CNN/results/generated_tables*.tex"
( cd RuleBased_ML_CNN && python3 -m experiments.make_paper_assets )

if [[ "$HAVE_LATEX" == true ]]; then
  step "4/6  Syncing tables into the manuscript"
  ( cd RuleBased_ML_CNN && python3 -m experiments.sync_tables_into_paper )

  step "5/6  Exporting PlantUML pipeline diagrams"
  if ! command -v plantuml &> /dev/null; then
    note "Warning: plantuml not found; skipping diagram export."
    note "Install with: sudo apt-get install plantuml"
  elif [[ ! -f occupancy_estimation_methods_split.puml ]]; then
    note "occupancy_estimation_methods_split.puml not found; skipping diagram export."
  else
    note "plantuml: $(command -v plantuml)"
    if plantuml -tpng -o latex/Figures occupancy_estimation_methods_split.puml 2>/dev/null; then
      note "✓ classical_rule_based.png, ML_based.png, CNN_based.png"
    else
      note "✗ failed to export PlantUML diagrams"
    fi
    rm -f classical_rule_based.png ML_based.png CNN_based.png 2>/dev/null
  fi

  if [[ "$BUILD_PDF" == true ]]; then
    step "6/6  Compiling paper PDF"
    ( cd latex && latexmk -pdf -interaction=nonstopmode template.tex >/dev/null 2>&1 || true
      printf '    pages     : %s\n' "$(grep -oE 'template.pdf \([0-9]+ pages' template.log | grep -oE '[0-9]+' || true)"
      printf '    overfull  : %s\n' "$(grep -c Overfull template.log || true)"
      printf '    undefined : %s\n' "$(grep -ci 'undefined\|multiply defined' template.log || true)" )
    printf '\n\033[1;32mDone.\033[0m  latex/template.pdf\n'
  else
    step "6/6  Skipped PDF build (--no-pdf)"
    printf '\n\033[1;32mDone.\033[0m\n'
  fi
else
  step "4-6/6  Skipped manuscript sync, diagrams and PDF build"
  note "no 'latex/' source folder next to this package (expected for the"
  note "standalone code+data release) -- rebuild the tables/figures step only."
  printf '\n\033[1;32mDone.\033[0m  RuleBased_ML_CNN/results\n'
fi

END_NS=$(date +%s%N)
TOTAL_NS=$(( END_NS - START_NS ))
printf '\033[1;35mTotal runtime: %s (mm:ss.s / hh:mm:ss.s)\033[0m\n' "$(fmt_duration_ns "$TOTAL_NS")"
