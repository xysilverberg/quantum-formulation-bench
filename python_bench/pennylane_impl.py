"""PennyLane implementations and timing harness for quantum-formulation-bench.

Paradigm: Functional differentiable QNodes (`@qml.qnode`) evaluated on:
  1. `pennylane_default`: `default.qubit` (pure Python/NumPy statevector backend).
  2. `pennylane_lightning`: `lightning.qubit` (optional C++ backend, auto-detected).

Endianness Convention (LaTeX Section A.3):
  PennyLane follows Nielsen & Chuang (2010) **big-endian** ordering (`wire 0` = MSB).
  No bit-reversal permutation is required when comparing against `rust_qsim`.

Optional GPU extension note (RTX 4050 6 GB VRAM):
  For `22 <= n <= 26`, install `pennylane-lightning-gpu` and switch to `lightning.gpu`.
  For `n <= 20`, CPU execution avoids PCIe host-to-device transfer overhead.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from typing import Any

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


def has_lightning_qubit() -> bool:
    """Return True if the C++ `lightning.qubit` device is available."""
    try:
        qml.device("lightning.qubit", wires=1)
        return True
    except Exception:
        return False


def _device_name(stack: str) -> str:
    if stack == "pennylane_default":
        return "default.qubit"
    if stack == "pennylane_lightning":
        return "lightning.qubit"
    raise ValueError(f"Unknown PennyLane stack: {stack}")


def grover_iterations(num_qubits: int) -> int:
    """Optimal Grover iteration count `R = floor((pi / 4) * sqrt(2^n))` (Eq. (C.12))."""
    return int(math.floor((math.pi / 4.0) * math.sqrt(1 << num_qubits)))


def _apply_mcz(num_qubits: int) -> None:
    """Apply full n-qubit Multi-Controlled-Z gate (Eq. (B.21))."""
    if num_qubits == 1:
        qml.PauliZ(wires=0)
    elif num_qubits == 2:
        qml.CZ(wires=[0, 1])
    else:
        target = num_qubits - 1
        controls = list(range(target))
        qml.ctrl(qml.PauliZ(wires=target), control=controls)


def _bell_circuit(x: int = 0, y: int = 0) -> None:
    """Bell-state preparation `CNOT_{0->1} (H x I) |x, y>` (Eq. (C.1)–(C.2))."""
    if x == 1:
        qml.PauliX(wires=0)
    if y == 1:
        qml.PauliX(wires=1)
    qml.Hadamard(wires=0)
    qml.CNOT(wires=[0, 1])


def _grover_circuit(num_qubits: int, target: int) -> None:
    """Grover's search circuit using `-D` diffuser for exact amplitude match (Eq. (C.4)–(C.12))."""
    zero_bits = [q for q in range(num_qubits) if ((target >> (num_qubits - 1 - q)) & 1) == 0]
    iters = grover_iterations(num_qubits)

    for q in range(num_qubits):
        qml.Hadamard(wires=q)

    for _ in range(iters):
        for q in zero_bits:
            qml.PauliX(wires=q)
        _apply_mcz(num_qubits)
        for q in zero_bits:
            qml.PauliX(wires=q)

        for q in range(num_qubits):
            qml.Hadamard(wires=q)
        for q in range(num_qubits):
            qml.PauliX(wires=q)
        _apply_mcz(num_qubits)
        for q in range(num_qubits):
            qml.PauliX(wires=q)
        for q in range(num_qubits):
            qml.Hadamard(wires=q)


def _qft_circuit(num_qubits: int, init_state: int = 0) -> None:
    """QFT circuit following Nielsen & Chuang Ch. 5.1 (Eq. (C.13)–(C.17))."""
    for q in range(num_qubits):
        if ((init_state >> (num_qubits - 1 - q)) & 1) == 1:
            qml.PauliX(wires=q)

    for j in range(num_qubits):
        qml.Hadamard(wires=j)
        for m in range(j + 1, num_qubits):
            phi = math.pi / (1 << (m - j))
            qml.ControlledPhaseShift(phi, wires=[m, j])

    for j in range(num_qubits // 2):
        qml.SWAP(wires=[j, num_qubits - 1 - j])


def get_bell_state(x: int, y: int, stack: str = "pennylane_default") -> np.ndarray:
    """Return big-endian statevector for Bell state `|beta_{xy}>`."""
    dev = qml.device(_device_name(stack), wires=2)

    @qml.qnode(dev)
    def circuit() -> Any:
        _bell_circuit(x, y)
        return qml.state()

    return np.asarray(circuit(), dtype=np.complex128)


def get_grover_state(
    num_qubits: int, target: int, stack: str = "pennylane_default"
) -> np.ndarray:
    """Return big-endian statevector after Grover search."""
    dev = qml.device(_device_name(stack), wires=num_qubits)

    @qml.qnode(dev)
    def circuit() -> Any:
        _grover_circuit(num_qubits, target)
        return qml.state()

    return np.asarray(circuit(), dtype=np.complex128)


def get_qft_state(
    num_qubits: int, init_state: int = 0, stack: str = "pennylane_default"
) -> np.ndarray:
    """Return big-endian statevector after QFT."""
    dev = qml.device(_device_name(stack), wires=num_qubits)

    @qml.qnode(dev)
    def circuit() -> Any:
        _qft_circuit(num_qubits, init_state)
        return qml.state()

    return np.asarray(circuit(), dtype=np.complex128)


def eval_param_and_grad(
    theta_val: float, stack: str = "pennylane_default"
) -> dict[str, Any]:
    """Evaluate parameterized statevector, `<Z0 Z1>`, `<Z0>`, and `qml.grad` derivatives."""
    dev_name = _device_name(stack)
    diff_method = "backprop" if dev_name == "default.qubit" else "parameter-shift"
    dev = qml.device(dev_name, wires=2)

    @qml.qnode(dev)
    def state_circuit(theta: float) -> Any:
        qml.RY(theta, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.state()

    @qml.qnode(dev, diff_method=diff_method)
    def zz_circuit(theta: Any) -> Any:
        qml.RY(theta, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))

    @qml.qnode(dev, diff_method=diff_method)
    def z0_circuit(theta: Any) -> Any:
        qml.RY(theta, wires=0)
        qml.CNOT(wires=[0, 1])
        return qml.expval(qml.PauliZ(0))

    th = pnp.array(theta_val, requires_grad=True)
    sv = np.asarray(state_circuit(theta_val), dtype=np.complex128)
    e_zz = float(zz_circuit(th))
    g_zz = float(qml.grad(zz_circuit)(th))
    e_z0 = float(z0_circuit(th))
    g_z0 = float(qml.grad(z0_circuit)(th))

    return {
        "statevector": sv,
        "e_zz": e_zz,
        "grad_zz": g_zz,
        "e_z0": e_z0,
        "grad_z0": g_z0,
    }


def _stats(xs: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(xs, dtype=np.float64)
    mean = float(arr.mean())
    median = float(np.median(arr))
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, median, std


def benchmark_pennylane(
    algo: str,
    num_qubits: int,
    stack: str = "pennylane_default",
    runs: int = 5,
    warmup: int = 2,
    target: int = 0,
    init_state: int = 0,
    theta: float = 1.234,
    steps: int = 1,
) -> dict[str, Any]:
    """Run timed benchmark separating `build_time_ms` (device + QNode) vs `exec_time_ms`."""
    dev_name = _device_name(stack)

    def _run_once() -> tuple[float, float]:
        if algo == "bell":
            t0 = time.perf_counter()
            dev = qml.device(dev_name, wires=2)

            @qml.qnode(dev)
            def circuit() -> Any:
                _bell_circuit(0, 0)
                return qml.state()

            t1 = time.perf_counter()
            _ = circuit()
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        if algo == "grover":
            t0 = time.perf_counter()
            dev = qml.device(dev_name, wires=num_qubits)

            @qml.qnode(dev)
            def circuit() -> Any:
                _grover_circuit(num_qubits, target)
                return qml.state()

            t1 = time.perf_counter()
            _ = circuit()
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        if algo == "qft":
            t0 = time.perf_counter()
            dev = qml.device(dev_name, wires=num_qubits)

            @qml.qnode(dev)
            def circuit() -> Any:
                _qft_circuit(num_qubits, init_state)
                return qml.state()

            t1 = time.perf_counter()
            _ = circuit()
            t2 = time.perf_counter()
            return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        if algo == "param_grad":
            diff_method = "backprop" if dev_name == "default.qubit" else "parameter-shift"
            t0 = time.perf_counter()
            dev = qml.device(dev_name, wires=2)
            obs = qml.PauliZ(0) @ qml.PauliZ(1) + qml.PauliZ(0)

            @qml.qnode(dev, diff_method=diff_method)
            def cost_circuit(th: Any) -> Any:
                qml.RY(th, wires=0)
                qml.CNOT(wires=[0, 1])
                return qml.expval(obs)

            grad_fn = qml.grad(cost_circuit)
            t1 = time.perf_counter()
            th = pnp.array(theta, requires_grad=True)
            lr = 0.05
            for _ in range(steps):
                g = grad_fn(th)
                th = pnp.array(float(th) - lr * float(g), requires_grad=True)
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
        "stack": stack,
        "num_qubits": 2 if algo in ("bell", "param_grad") else num_qubits,
        "runs": runs,
        "build_mean_ms": b_mean,
        "exec_mean_ms": e_mean,
        "total_mean_ms": t_mean,
        "total_median_ms": t_med,
        "total_std_ms": t_std,
        "peak_mem_mb": peak_mem_mb,
    }
