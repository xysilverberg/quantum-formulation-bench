"""Unified multi-stack benchmark orchestrator for quantum-formulation-bench.

Runs:
  - `rust_seq` (pure Rust single-threaded release binary)
  - `rust_par` (pure Rust rayon multi-threaded release binary)
  - `qiskit_statevector` (`Statevector.from_instruction`)
  - `qiskit_aer` (`AerSimulator(method="statevector")`)
  - `pennylane_default` (`default.qubit`)
  - `pennylane_lightning` (`lightning.qubit`, if installed)

Writes unified results to `results/benchmark_results.csv` with schema:
  algorithm,stack,num_qubits,runs,build_mean_ms,exec_mean_ms,
  total_mean_ms,total_median_ms,total_std_ms,peak_mem_mb
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pennylane_impl import benchmark_pennylane, has_lightning_qubit
from qiskit_impl import benchmark_qiskit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUST_DIR = PROJECT_ROOT / "rust_qsim"
RUST_BIN = RUST_DIR / "target" / "release" / "rust_qsim"
CSV_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"

CSV_FIELDS = [
    "algorithm",
    "stack",
    "num_qubits",
    "runs",
    "build_mean_ms",
    "exec_mean_ms",
    "total_mean_ms",
    "total_median_ms",
    "total_std_ms",
    "peak_mem_mb",
]

QFT_QUBITS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
GROVER_QUBITS = [2, 3, 4, 5, 6, 8, 10, 12, 14]
PARAM_STEPS = [1, 10, 100, 1000]
PER_CONFIG_TIMEOUT_S = 90.0

def ensure_rust_release() -> None:
    if not RUST_BIN.exists():
        print("Building rust_qsim in release mode...")
        subprocess.run(
            ["cargo", "build", "--release"],
            cwd=RUST_DIR,
            check=True,
        )

def run_rust_bench(
    algo_cli: str,
    num_qubits: int,
    mode: str,
    runs: int,
    warmup: int = 2,
    target: int = 0,
    init_state: int = 0,
    theta: float = 1.234,
    steps: int = 1,
) -> dict[str, Any]:
    cmd = [
        str(RUST_BIN),
        "--algo",
        algo_cli,
        "--qubits",
        str(num_qubits),
        "--mode",
        mode,
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--target",
        str(target),
        "--init-state",
        str(init_state),
        "--theta",
        repr(theta),
        "--steps",
        str(steps),
    ]
    proc = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        timeout=PER_CONFIG_TIMEOUT_S,
    )
    line = proc.stdout.strip().splitlines()[-1]
    parts = line.split(",")
    return {
        "algorithm": parts[0],
        "stack": parts[1],
        "num_qubits": int(parts[2]),
        "runs": int(parts[3]),
        "build_mean_ms": float(parts[4]),
        "exec_mean_ms": float(parts[5]),
        "total_mean_ms": float(parts[6]),
        "total_median_ms": float(parts[7]),
        "total_std_ms": float(parts[8]),
        "peak_mem_mb": float(parts[9]),
    }

def _worker_call(q: mp.Queue, fn: Any, kwargs: dict[str, Any]) -> None:
    try:
        res = fn(**kwargs)
        q.put(("ok", res))
    except Exception as exc:
        q.put(("err", str(exc)))

def _run_python_with_timeout(fn: Any, kwargs: dict[str, Any], label: str) -> dict[str, Any] | None:
    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_worker_call, args=(q, fn, kwargs))
    proc.start()
    proc.join(timeout=PER_CONFIG_TIMEOUT_S)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
            proc.join()
        print(f"  [SKIP TIMEOUT >{PER_CONFIG_TIMEOUT_S:.0f}s] {label}")
        return None
    if not q.empty():
        status, payload = q.get()
        if status == "ok":
            return payload
        print(f"  [SKIP ERROR] {label}: {payload}")
        return None
    print(f"  [SKIP ERROR] {label}: worker exited with code {proc.exitcode}")
    return None

def main() -> None:
    t_start = time.perf_counter()
    ensure_rust_release()

    use_lightning = has_lightning_qubit()
    print(f"Detected lightning.qubit: {use_lightning}")

    qk_stacks = ["qiskit_statevector", "qiskit_aer"]
    pl_stacks = ["pennylane_default"] + (["pennylane_lightning"] if use_lightning else [])

    rows: list[dict[str, Any]] = []
    skip_qft: set[str] = set()
    skip_grover: set[str] = set()

    def _emit(row: dict[str, Any]) -> None:
        rows.append(row)
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = len(rows) == 1
        with CSV_PATH.open("w" if write_hdr else "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_hdr:
                writer.writeheader()
            writer.writerow(row)
        print(
            f"  {row['algorithm']:15s} | {row['stack']:19s} | n={row['num_qubits']:2d} | "
            f"build={row['build_mean_ms']:8.3f} ms | exec={row['exec_mean_ms']:9.3f} ms | "
            f"total={row['total_mean_ms']:9.3f} ms"
        )

    print("\n=== Bell State (n=2) ===")
    for mode in ("seq", "par"):
        _emit(run_rust_bench("bell", 2, mode, runs=10, warmup=2))
    for qs in qk_stacks:
        res = _run_python_with_timeout(
            benchmark_qiskit,
            {"algo": "bell", "num_qubits": 2, "backend": qs, "runs": 10, "warmup": 2},
            f"bell/{qs}",
        )
        if res:
            _emit(res)
    for ps in pl_stacks:
        res = _run_python_with_timeout(
            benchmark_pennylane,
            {"algo": "bell", "num_qubits": 2, "stack": ps, "runs": 10, "warmup": 2},
            f"bell/{ps}",
        )
        if res:
            _emit(res)

    print("\n=== Quantum Fourier Transform (QFT) ===")
    for n in QFT_QUBITS:
        runs = 7 if n <= 14 else 3
        init_state = (1 << (n - 1)) + 1 if n >= 2 else 0
        for mode in ("seq", "par"):
            _emit(run_rust_bench("qft", n, mode, runs=runs, warmup=2, init_state=init_state))
        for qs in qk_stacks:
            if qs in skip_qft:
                continue
            res = _run_python_with_timeout(
                benchmark_qiskit,
                {
                    "algo": "qft",
                    "num_qubits": n,
                    "backend": qs,
                    "runs": runs,
                    "warmup": 2,
                    "init_state": init_state,
                },
                f"qft/{qs}/n={n}",
            )
            if res:
                _emit(res)
                if res["total_mean_ms"] > 20_000.0:
                    skip_qft.add(qs)
            else:
                skip_qft.add(qs)
        for ps in pl_stacks:
            if ps in skip_qft:
                continue
            res = _run_python_with_timeout(
                benchmark_pennylane,
                {
                    "algo": "qft",
                    "num_qubits": n,
                    "stack": ps,
                    "runs": runs,
                    "warmup": 2,
                    "init_state": init_state,
                },
                f"qft/{ps}/n={n}",
            )
            if res:
                _emit(res)
                if res["total_mean_ms"] > 20_000.0:
                    skip_qft.add(ps)
            else:
                skip_qft.add(ps)

    print("\n=== Grover's Search Algorithm ===")
    for n in GROVER_QUBITS:
        runs = 5 if n <= 10 else 3
        target = (1 << n) // 3 * 2 + 1
        target = min(target, (1 << n) - 1)
        for mode in ("seq", "par"):
            _emit(run_rust_bench("grover", n, mode, runs=runs, warmup=2, target=target))
        for qs in qk_stacks:
            if qs in skip_grover:
                continue
            res = _run_python_with_timeout(
                benchmark_qiskit,
                {
                    "algo": "grover",
                    "num_qubits": n,
                    "backend": qs,
                    "runs": runs,
                    "warmup": 2,
                    "target": target,
                },
                f"grover/{qs}/n={n}",
            )
            if res:
                _emit(res)
                if res["total_mean_ms"] > 4_000.0:
                    skip_grover.add(qs)
            else:
                skip_grover.add(qs)
        for ps in pl_stacks:
            if ps in skip_grover:
                continue
            res = _run_python_with_timeout(
                benchmark_pennylane,
                {
                    "algo": "grover",
                    "num_qubits": n,
                    "stack": ps,
                    "runs": runs,
                    "warmup": 2,
                    "target": target,
                },
                f"grover/{ps}/n={n}",
            )
            if res:
                _emit(res)
                if res["total_mean_ms"] > 2_000.0:
                    skip_grover.add(ps)
            else:
                skip_grover.add(ps)

    print("\n=== Parameterized Circuit + Gradient Loop (n=2) ===")
    for steps in PARAM_STEPS:
        runs = 5 if steps <= 100 else 3
        for mode in ("seq",):
            _emit(run_rust_bench("param-grad", 2, mode, runs=runs, warmup=2, theta=1.234, steps=steps))
        for qs in qk_stacks:
            res = _run_python_with_timeout(
                benchmark_qiskit,
                {
                    "algo": "param_grad",
                    "num_qubits": 2,
                    "backend": qs,
                    "runs": runs,
                    "warmup": 2,
                    "theta": 1.234,
                    "steps": steps,
                },
                f"param_grad/{qs}/steps={steps}",
            )
            if res:
                _emit(res)
        for ps in pl_stacks:
            res = _run_python_with_timeout(
                benchmark_pennylane,
                {
                    "algo": "param_grad",
                    "num_qubits": 2,
                    "stack": ps,
                    "runs": runs,
                    "warmup": 2,
                    "theta": 1.234,
                    "steps": steps,
                },
                f"param_grad/{ps}/steps={steps}",
            )
            if res:
                _emit(res)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - t_start
    print(f"\nSaved {len(rows)} benchmark rows to {CSV_PATH} in {elapsed:.1f}s")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
