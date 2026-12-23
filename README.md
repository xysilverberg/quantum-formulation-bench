# Performance Comparison of Rust and Python for Quantum Algorithm Simulation

![Rust](https://img.shields.io/badge/Rust-1.99+-000000?logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Qiskit](https://img.shields.io/badge/Qiskit-2.6+-6929C4)
![PennyLane](https://img.shields.io/badge/PennyLane-0.45+-1A1A2E)
![REVTeX](https://img.shields.io/badge/Paper-REVTeX_4.2_(APS/PRA)-005A9C)
![License](https://img.shields.io/badge/License-MIT-green)

A reproducible benchmark comparing a zero-matrix-allocation bitwise statevector
engine in pure **Rust** against **Python** quantum simulation using the
**Qiskit** (`Statevector` & `AerSimulator`) and **PennyLane** (`default.qubit`
& `lightning.qubit`) libraries, accompanied by an APS **REVTeX 4.2** report
complete with mathematical and circuit appendices.

## Documents

- **English Benchmark Paper (REVTeX 4.2, with mathematical & circuit appendices):**
  [docs/paper/main.pdf](docs/paper/main.pdf) | [docs/paper/main.tex](docs/paper/main.tex) | [docs/paper/references.bib](docs/paper/references.bib)
- **Extended Derivations (LaTeX + `quantikz`):**
  [docs/quantum_first_principles.pdf](docs/quantum_first_principles.pdf) | [docs/quantum_first_principles.tex](docs/quantum_first_principles.tex)

## Highlights

- **Exact Cross-Stack Equivalence (16/16 checks passed):**
  Four Bell states, Grover's search (`n = 3, 4, 6`), QFT (`n = 2, 4, 6`), and a
  parameterized two-qubit variational circuit with analytic parameter-shift
  gradients across six angles, achieving state fidelity `F >= 1 - 1.8e-14`, maximum
  probability error `<= 3.7e-14`.
- **Zero-Matrix-Allocation Rust Engine (`rust_qsim/`):**
  In-place bitwise updates with both sequential (`rust_seq`) and Rayon
  data-parallel (`rust_par`) modes.
- **Endianness Alignment:**
  Explicit bit-reversal permutation reconciling Qiskit's little-endian ordering
  with Nielsen & Chuang / Rust / PennyLane big-endian convention.
- **Clean Build vs. Execution Profiling:**
  Separates circuit/buffer setup overhead from pure statevector evolution across
  `n = 2..20` qubits (QFT), `n = 2..14` (Grover), and `1..1000` variational steps.

## Visual Results

| Scaling (QFT & Grover) | Build vs. Execution Curves |
|---|---|
| ![Scaling](results/figures/fig1_scaling_log.png) | ![Overhead Curves](results/figures/fig2_overhead_curves.png) |

| Speedup Relative to Native Rust | Variational Loop & Step Latency |
|---|---|
| ![Speedup](results/figures/fig3_speedup_ratio.png) | ![Variational](results/figures/fig4_param_grad_comparison.png) |

## Key Findings

Measured on **13th Gen Intel Core i5-13420H** (12 logical threads, Ubuntu Linux;
NVIDIA RTX 4050 6 GB VRAM reserved for optional GPU extensions at `22 <= n <= 26`):

| Scenario | Rust (Seq) | Rust (Par) | Qiskit (SV) | Qiskit (Aer) | PL (`default`) | PL (`lightning`) |
|---|---:|---:|---:|---:|---:|---:|
| Bell (`n = 2`) | 0.0001 ms | 0.0001 ms | 1.04 ms | 3.39 ms | 6.62 ms | 6.16 ms |
| QFT (`n = 16`) | 10.35 ms | 23.06 ms | 291.51 ms | 276.24 ms | 593.77 ms | 72.67 ms |
| QFT (`n = 20`) | 223.74 ms | **139.47 ms** | 5230.89 ms | 396.37 ms | 3338.35 ms | 398.75 ms |
| Grover (`n = 12`) | **12.36 ms** | 498.11 ms | 5020.02 ms | 367.80 ms | N/A | 390.46 ms |
| Grover (`n = 14`) | **69.62 ms** | 1175.65 ms | N/A | 785.58 ms | N/A | 934.13 ms |
| Variational (1000 steps) | **0.4031 ms** | N/A | 2861.42 ms | 5876.95 ms | 12658.91 ms | N/A |

See [results/summary_table.md](results/summary_table.md) for the complete
decision matrix and [results/validation_report.json](results/validation_report.json)
for full equivalence metrics.

## Repository Structure

```text
quantum-formulation-bench/
├── LICENSE
├── README.md
├── run_all.sh
├── docs/
│   ├── paper/
│   │   ├── main.tex
│   │   ├── main.pdf
│   │   ├── references.bib
│   │   └── figures/
│   ├── quantum_first_principles.tex
│   └── quantum_first_principles.pdf
├── rust_qsim/
│   ├── Cargo.toml
│   ├── Cargo.lock
│   └── src/
│       ├── lib.rs
│       ├── gates.rs
│       ├── algorithms.rs
│       └── main.rs
├── python_bench/
│   ├── requirements.txt
│   ├── qiskit_impl.py
│   ├── pennylane_impl.py
│   ├── verify_equivalence.py
│   ├── run_all_benchmarks.py
│   └── plot_benchmarks.py
└── results/
    ├── benchmark_results.csv
    ├── validation_report.json
    ├── summary_table.md
    └── figures/
        ├── fig1_scaling_log.{png,pdf}
        ├── fig2_overhead_curves.{png,pdf}
        ├── fig3_speedup_ratio.{png,pdf}
        └── fig4_param_grad_comparison.{png,pdf}
```

## Quick Start

### 1. Set Up Python Environment
```bash
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -r python_bench/requirements.txt
```

### 2. Run the Pipeline
```bash
./run_all.sh
./run_all.sh --bench-only
./run_all.sh --help
```

### 3. Upload the Paper to Overleaf
Zip `docs/paper/` and upload it directly to Overleaf (uses standard `revtex4-2`
and `\graphicspath{{figures/}}`).

## Acknowledgments

Development, debugging, and manuscript drafting were assisted by **Antigravity**.

## License

Released under the [MIT License](LICENSE).
