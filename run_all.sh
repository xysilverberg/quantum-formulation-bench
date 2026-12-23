#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_cache}"

RUN_LATEX=1
RUN_RUST=1
RUN_VERIFY=1
RUN_BENCH=1
RUN_PLOT=1

print_usage() {
    cat <<'EOF'
Usage: ./run_all.sh [OPTIONS]

Runs the full quantum-formulation-bench pipeline (default: all 5 stages).

Options:
  --all            Run all 5 stages (default)
  --bench-only     Run only benchmarking and plotting (stages 4 & 5)
  --skip-latex     Skip stage 1 (LaTeX PDF compilation)
  --skip-rust      Skip stage 2 (Rust unit tests & release build)
  --skip-verify    Skip stage 3 (cross-stack numerical equivalence check)
  --skip-bench     Skip stage 4 (multi-stack benchmark suite)
  --skip-plot      Skip stage 5 (publication figures & summary table)
  -h, --help       Show this help message and exit

Examples:
  ./run_all.sh                     # Full pipeline (all 5 stages)
  ./run_all.sh --bench-only        # Benchmarks + plots only
  ./run_all.sh --skip-latex        # Everything except LaTeX PDF compilation
  ./run_all.sh --skip-rust --skip-latex
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            RUN_LATEX=1
            RUN_RUST=1
            RUN_VERIFY=1
            RUN_BENCH=1
            RUN_PLOT=1
            shift
            ;;
        --bench-only)
            RUN_LATEX=0
            RUN_RUST=0
            RUN_VERIFY=0
            RUN_BENCH=1
            RUN_PLOT=1
            shift
            ;;
        --skip-latex)
            RUN_LATEX=0
            shift
            ;;
        --skip-rust)
            RUN_RUST=0
            shift
            ;;
        --skip-verify)
            RUN_VERIFY=0
            shift
            ;;
        --skip-bench)
            RUN_BENCH=0
            shift
            ;;
        --skip-plot)
            RUN_PLOT=0
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            print_usage >&2
            exit 1
            ;;
    esac
done

PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
if [[ $RUN_VERIFY -eq 1 || $RUN_BENCH -eq 1 || $RUN_PLOT -eq 1 ]]; then
    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "Error: Python virtual environment not found at $PYTHON_BIN" >&2
        echo "Set it up with:" >&2
        echo "  uv venv --python python3.12 .venv" >&2
        echo "  uv pip install --python .venv/bin/python -r python_bench/requirements.txt" >&2
        exit 1
    fi
fi

if [[ $RUN_LATEX -eq 1 ]]; then
    if ! command -v pdflatex >/dev/null 2>&1; then
        echo "Error: pdflatex not found in PATH. Install TeX Live or pass --skip-latex." >&2
        exit 1
    fi
fi

if [[ $RUN_RUST -eq 1 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "Error: cargo not found in PATH. Install Rust or pass --skip-rust." >&2
        exit 1
    fi
fi

TOTAL_START=$SECONDS

run_stage() {
    local title="$1"
    shift
    echo ""
    echo "=================================================================="
    echo "$title"
    echo "=================================================================="
    local stage_start=$SECONDS
    "$@"
    local stage_elapsed=$((SECONDS - stage_start))
    echo "--- Done in ${stage_elapsed}s ---"
}

compile_latex() {
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs docs/quantum_first_principles.tex >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs docs/quantum_first_principles.tex >/dev/null
    rm -f docs/quantum_first_principles.aux \
          docs/quantum_first_principles.log \
          docs/quantum_first_principles.out \
          docs/quantum_first_principles.toc
    echo "Generated docs/quantum_first_principles.pdf"
}

build_and_test_rust() {
    (
        cd rust_qsim
        cargo test
        cargo build --release
    )
}

if [[ $RUN_LATEX -eq 1 ]]; then
    run_stage "[Stage 1/5] Compile LaTeX First-Principles Document" compile_latex
else
    echo "[Stage 1/5] Skipping LaTeX compilation"
fi

if [[ $RUN_RUST -eq 1 ]]; then
    run_stage "[Stage 2/5] Rust Unit Tests & Release Build" build_and_test_rust
else
    echo "[Stage 2/5] Skipping Rust tests & release build"
fi

if [[ $RUN_VERIFY -eq 1 ]]; then
    run_stage "[Stage 3/5] Cross-Stack Numerical Equivalence Verification" "$PYTHON_BIN" -u python_bench/verify_equivalence.py
else
    echo "[Stage 3/5] Skipping cross-stack verification"
fi

if [[ $RUN_BENCH -eq 1 ]]; then
    run_stage "[Stage 4/5] Multi-Stack Benchmark Suite (Rust vs Qiskit vs PennyLane)" "$PYTHON_BIN" -u python_bench/run_all_benchmarks.py
else
    echo "[Stage 4/5] Skipping benchmark suite"
fi

if [[ $RUN_PLOT -eq 1 ]]; then
    run_stage "[Stage 5/5] Generate Publication Plots & Summary Table" "$PYTHON_BIN" python_bench/plot_benchmarks.py
else
    echo "[Stage 5/5] Skipping plotting"
fi

TOTAL_ELAPSED=$((SECONDS - TOTAL_START))
echo ""
echo "=================================================================="
echo "Pipeline completed in ${TOTAL_ELAPSED}s"
echo "Key outputs:"
[[ -f docs/quantum_first_principles.pdf ]] && echo "  - docs/quantum_first_principles.pdf"
[[ -f rust_qsim/target/release/rust_qsim ]] && echo "  - rust_qsim/target/release/rust_qsim"
[[ -f results/validation_report.json ]] && echo "  - results/validation_report.json"
[[ -f results/benchmark_results.csv ]] && echo "  - results/benchmark_results.csv"
[[ -f results/summary_table.md ]] && echo "  - results/summary_table.md"
[[ -d results/figures ]] && echo "  - results/figures/"
echo "=================================================================="
