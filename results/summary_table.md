# Benchmark Summary & Stack Selection Guide

Generated automatically from `results/benchmark_results.csv`.

## 1. Key Measured Timings

| Scenario | Rust (Seq) | Rust (Par) | Qiskit (SV) | Qiskit (Aer) | PennyLane (default) | PennyLane (lightning) |
|---|---:|---:|---:|---:|---:|---:|
| Bell ($n=2$) | 0.0001 ms | 0.0001 ms | 1.04 ms | 3.39 ms | 6.62 ms | 6.16 ms |
| QFT ($n=16$) | 10.35 ms | 23.06 ms | 291.51 ms | 276.24 ms | 593.77 ms | 72.67 ms |
| QFT ($n=20$) | 223.74 ms | 139.47 ms | 5230.89 ms | 396.37 ms | 3338.35 ms | 398.75 ms |
| Grover ($n=12$) | 12.36 ms | 498.11 ms | 5020.02 ms | 367.80 ms | N/A | 390.46 ms |
| Variational (1000 steps) | 0.4031 ms | N/A | 2861.42 ms | 5876.95 ms | 12658.91 ms | N/A |

## 2. Parallelism Crossover & Speedup Ratios

- **QFT `Rust (Par) < Rust (Seq)` crossover ($n \ge 10$):** `n = 20` (139.47 ms)
- **Grover `Rust (Par) < Rust (Seq)` crossover ($n \ge 10$):** not reached in tested range
- **Best Rust speedup vs. Qiskit Aer on QFT $n=16$:** 26.69x
- **Best Rust speedup vs. PennyLane `default.qubit` on QFT $n=16$:** 57.38x

## 3. Practical Stack Selection Matrix

| Workload / Regime | Recommended Stack | Data-Driven Rationale |
|---|---|---|
| **Fast small loops** ($n \le 8$, Bell) | **Pure Rust (`rust_seq`)** | Zero Python dispatch overhead; Bell completes in 0.0001 ms vs 1.04 ms (Qiskit SV) and 6.62 ms (PennyLane). |
| **Heavy CPU kernels** ($14 \le n \le 20$) | **Pure Rust (`rust_seq` / `rust_par`)** | In-place bitwise updates with minimal footprint; QFT $n=20$ completes in 139.47 ms. |
| **Transpilation & quantum hardware** | **Qiskit (`Aer` / IBM Cloud)** | Mature compiler passes and direct hardware ecosystem. |
| **Rapid QML / VQE prototyping** | **PennyLane (`default` / `lightning`)** | Effortless declarative `qml.grad` automatic differentiation (1000 steps in 12658.91 ms). |
| **Large VRAM regime** ($22 \le n \le 26$) | **GPU backends** | `cudarc` / `qiskit-aer-gpu` / `lightning.gpu` once statevectors outgrow CPU cache. |
