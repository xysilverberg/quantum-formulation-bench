"""Qiskit (>=1.x) implementations and timing harness for quantum-formulation-bench.

Paradigm: Object-oriented circuit builder (`QuantumCircuit`) evaluated on two backends:
  1. `qiskit_statevector`: `Statevector.from_instruction(qc)` (NumPy/Python-light statevector).
  2. `qiskit_aer`: `AerSimulator(method="statevector")` with `save_statevector()` (C++ backend).

IMPORTANT — Endianness Convention (LaTeX Section A.3, Eq. (A.12)–(A.13)):
  Qiskit orders basis bits in **little-endian** order (`q_0` = LSB).
  Applying identical wire indices `(0, ..., n-1)` as Rust/PennyLane produces amplitudes in
  little-endian order. Calling :func:`reverse_qubit_order` applies the bit-reversal permutation
  `P_rev^(n)` (Eq. (A.13)) to match Nielsen & Chuang (2010) **big-endian** order exactly.

Optional GPU extension note (RTX 4050 6 GB VRAM):
  For `22 <= n <= 26`, install `qiskit-aer-gpu` and instantiate
  `AerSimulator(method="statevector", device="GPU")`. For `n <= 20`, CPU execution avoids PCIe
  host-to-device transfer overhead.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

_AER_SIM = AerSimulator(method="statevector")

def reverse_qubit_order(statevector: np.ndarray, num_qubits: int) -> np.ndarray:
    """Convert Qiskit little-endian statevector to Nielsen & Chuang big-endian order.

    Implements the involutive bit-reversal permutation `P_rev^(n)` from LaTeX Eq. (A.13):
        alpha_BE[x] = alpha_LE[rev_n(x)]
    """
    arr = np.asarray(statevector, dtype=np.complex128)
    if num_qubits <= 1:
        return arr.copy()
    axes = tuple(range(num_qubits - 1, -1, -1))
    return arr.reshape((2,) * num_qubits).transpose(axes).reshape(-1)

def grover_iterations(num_qubits: int) -> int:
    """Optimal Grover iteration count `R = floor((pi / 4) * sqrt(2^n))` (Eq. (C.12))."""
    return int(math.floor((math.pi / 4.0) * math.sqrt(1 << num_qubits)))

def build_bell_circuit(x: int = 0, y: int = 0) -> QuantumCircuit:
    """Build Bell-state circuit `CNOT_{0->1} (H x I) |x, y>` (Eq. (C.1)–(C.2))."""
    if x not in (0, 1) or y not in (0, 1):
        raise ValueError("Bell indices x, y must be 0 or 1")
    qc = QuantumCircuit(2)
    if x == 1:
        qc.x(0)
    if y == 1:
        qc.x(1)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _apply_mcz(qc: QuantumCircuit, num_qubits: int) -> None:
    """Apply full n-qubit Multi-Controlled-Z gate using `H * MCX * H` (Eq. (B.21))."""
    if num_qubits == 1:
        qc.z(0)
    elif num_qubits == 2:
        qc.cz(0, 1)
    else:
        target = num_qubits - 1
        controls = list(range(target))
        qc.h(target)
        qc.mcx(controls, target)
        qc.h(target)

def build_grover_circuit(num_qubits: int, target: int) -> QuantumCircuit:
    """Build Grover's search circuit using `-D` diffuser for exact amplitude match (Eq. (C.4)–(C.12))."""
    dim = 1 << num_qubits
    if not (0 <= target < dim):
        raise ValueError(f"target {target} out of range for {num_qubits} qubits")

    qc = QuantumCircuit(num_qubits)
    zero_bits = [q for q in range(num_qubits) if ((target >> (num_qubits - 1 - q)) & 1) == 0]
    iters = grover_iterations(num_qubits)

    qc.h(range(num_qubits))

    for _ in range(iters):
        if zero_bits:
            qc.x(zero_bits)
        _apply_mcz(qc, num_qubits)
        if zero_bits:
            qc.x(zero_bits)

        qc.h(range(num_qubits))
        qc.x(range(num_qubits))
        _apply_mcz(qc, num_qubits)
        qc.x(range(num_qubits))
        qc.h(range(num_qubits))

    return qc

def build_qft_circuit(num_qubits: int, init_state: int = 0) -> QuantumCircuit:
    """Build QFT circuit following Nielsen & Chuang Ch. 5.1 (Eq. (C.13)–(C.17))."""
    dim = 1 << num_qubits
    if not (0 <= init_state < dim):
        raise ValueError(f"init_state {init_state} out of range for {num_qubits} qubits")

    qc = QuantumCircuit(num_qubits)
    for q in range(num_qubits):
        if ((init_state >> (num_qubits - 1 - q)) & 1) == 1:
            qc.x(q)

    for j in range(num_qubits):
        qc.h(j)
        for m in range(j + 1, num_qubits):
            phi = math.pi / (1 << (m - j))
            qc.cp(phi, m, j)

    for j in range(num_qubits // 2):
        qc.swap(j, num_qubits - 1 - j)

    return qc

def build_param_circuit() -> tuple[QuantumCircuit, Parameter]:
    """Build parameterized 2-qubit circuit `CNOT_{0->1} (RY(theta) x I) |00>` (Eq. (C.18))."""
    theta = Parameter("theta")
    qc = QuantumCircuit(2)
    qc.ry(theta, 0)
    qc.cx(0, 1)
    return qc, theta

def _run_statevector(qc: QuantumCircuit, num_qubits: int, backend: str) -> np.ndarray:
    """Execute circuit on chosen Qiskit backend and return big-endian statevector."""
    if backend == "qiskit_statevector":
        raw = Statevector.from_instruction(qc).data
        return reverse_qubit_order(raw, num_qubits)
    if backend == "qiskit_aer":
        qc_sim = qc.copy()
        qc_sim.save_statevector()
        result = _AER_SIM.run(qc_sim, shots=1).result()
        raw = np.asarray(result.data(0)["statevector"], dtype=np.complex128)
        return reverse_qubit_order(raw, num_qubits)
    raise ValueError(f"Unknown Qiskit backend: {backend}")

def get_bell_state(x: int, y: int, backend: str = "qiskit_statevector") -> np.ndarray:
    """Return big-endian statevector for Bell state `|beta_{xy}>`."""
    qc = build_bell_circuit(x, y)
    return _run_statevector(qc, 2, backend)

def get_grover_state(
    num_qubits: int, target: int, backend: str = "qiskit_statevector"
) -> np.ndarray:
    """Return big-endian statevector after Grover search."""
    qc = build_grover_circuit(num_qubits, target)
    return _run_statevector(qc, num_qubits, backend)

def get_qft_state(
    num_qubits: int, init_state: int = 0, backend: str = "qiskit_statevector"
) -> np.ndarray:
    """Return big-endian statevector after QFT."""
    qc = build_qft_circuit(num_qubits, init_state)
    return _run_statevector(qc, num_qubits, backend)

def eval_param_and_grad(
    theta_val: float, backend: str = "qiskit_statevector"
) -> dict[str, Any]:
    """Evaluate parameterized statevector, `<Z0 Z1>`, `<Z0>`, and parameter-shift gradients.

    In Qiskit little-endian Pauli strings, qubit 0 is the rightmost character:
      - `Z_0 x Z_1` -> `"ZZ"` (Eq. (C.19))
      - `Z_0 x I_1` -> `"IZ"` (Eq. (C.20))
    """
    obs_zz = SparsePauliOp("ZZ")
    obs_z0 = SparsePauliOp("IZ")
    template, param = build_param_circuit()

    def _eval(val: float) -> tuple[np.ndarray, float, float]:
        bound = template.assign_parameters({param: val})
        if backend == "qiskit_statevector":
            sv_le = Statevector.from_instruction(bound)
            e_zz = float(np.real(sv_le.expectation_value(obs_zz)))
            e_z0 = float(np.real(sv_le.expectation_value(obs_z0)))
            return reverse_qubit_order(sv_le.data, 2), e_zz, e_z0
        sv_be = _run_statevector(bound, 2, backend)
        sv_le = Statevector(reverse_qubit_order(sv_be, 2))
        e_zz = float(np.real(sv_le.expectation_value(obs_zz)))
        e_z0 = float(np.real(sv_le.expectation_value(obs_z0)))
        return sv_be, e_zz, e_z0

    sv_be, e_zz, e_z0 = _eval(theta_val)
    _, e_zz_p, e_z0_p = _eval(theta_val + math.pi / 2.0)
    _, e_zz_m, e_z0_m = _eval(theta_val - math.pi / 2.0)

    return {
        "statevector": sv_be,
        "e_zz": e_zz,
        "grad_zz": 0.5 * (e_zz_p - e_zz_m),
        "e_z0": e_z0,
        "grad_z0": 0.5 * (e_z0_p - e_z0_m),
    }

def _stats(xs: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(xs, dtype=np.float64)
    mean = float(arr.mean())
    median = float(np.median(arr))
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, median, std

def benchmark_qiskit(
    algo: str,
    num_qubits: int,
    backend: str = "qiskit_statevector",
    runs: int = 5,
    warmup: int = 2,
    target: int = 0,
    init_state: int = 0,
    theta: float = 1.234,
    steps: int = 1,
) -> dict[str, Any]:
    """Run timed benchmark separating `build_time_ms` vs `exec_time_ms`."""

    def _run_once() -> tuple[float, float]:
        if algo == "bell":
            t0 = time.perf_counter()
            qc = build_bell_circuit(0, 0)
            if backend == "qiskit_aer":
                qc.save_statevector()
            t1 = time.perf_counter()
            if backend == "qiskit_statevector":
                _ = Statevector.from_instruction(qc).data
            else:
                _ = _AER_SIM.run(qc, shots=1).result().data(0)["statevector"]
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        if algo == "grover":
            t0 = time.perf_counter()
            qc = build_grover_circuit(num_qubits, target)
            if backend == "qiskit_aer":
                qc.save_statevector()
            t1 = time.perf_counter()
            if backend == "qiskit_statevector":
                _ = Statevector.from_instruction(qc).data
            else:
                _ = _AER_SIM.run(qc, shots=1).result().data(0)["statevector"]
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        if algo == "qft":
            t0 = time.perf_counter()
            qc = build_qft_circuit(num_qubits, init_state)
            if backend == "qiskit_aer":
                qc.save_statevector()
            t1 = time.perf_counter()
            if backend == "qiskit_statevector":
                _ = Statevector.from_instruction(qc).data
            else:
                _ = _AER_SIM.run(qc, shots=1).result().data(0)["statevector"]
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        if algo == "param_grad":
            obs_cost = SparsePauliOp(["ZZ", "IZ"], coeffs=[1.0, 1.0])
            t0 = time.perf_counter()
            template, param = build_param_circuit()
            if backend == "qiskit_aer":
                template.save_statevector()
            t1 = time.perf_counter()
            th = theta
            lr = 0.05
            for _ in range(steps):
                for shift in (0.0, math.pi / 2.0, -math.pi / 2.0):
                    bound = template.assign_parameters({param: th + shift})
                    if backend == "qiskit_statevector":
                        sv_le = Statevector.from_instruction(bound)
                    else:
                        data = _AER_SIM.run(bound, shots=1).result().data(0)["statevector"]
                        sv_le = Statevector(data)
                    val = float(np.real(sv_le.expectation_value(obs_cost)))
                    if shift == math.pi / 2.0:
                        ep = val
                    elif shift == -math.pi / 2.0:
                        em = val
                th -= lr * 0.5 * (ep - em)
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        raise ValueError(f"Unsupported algo: {algo}")

    for _ in range(warmup):
        _run_once()

    tracemalloc.start()
    build_times: list[float] = []
    exec_times: list[float] = []
    total_times: list[float] = []
    for _ in range(runs):
        b, e = _run_once()
        build_times.append(b)
        exec_times.append(e)
        total_times.append(b + e)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    sv_bytes = (1 << num_qubits) * 16
    peak_mem_mb = max(peak_bytes, sv_bytes) / (1024.0 * 1024.0)

    b_mean, _, _ = _stats(build_times)
    e_mean, _, _ = _stats(exec_times)
    t_mean, t_med, t_std = _stats(total_times)
    algo_label = f"param_grad_{steps}" if algo == "param_grad" else algo

    return {
        "algorithm": algo_label,
        "stack": backend,
        "num_qubits": 2 if algo in ("bell", "param_grad") else num_qubits,
        "runs": runs,
        "build_mean_ms": b_mean,
        "exec_mean_ms": e_mean,
        "total_mean_ms": t_mean,
        "total_median_ms": t_med,
        "total_std_ms": t_std,
        "peak_mem_mb": peak_mem_mb,
    }
