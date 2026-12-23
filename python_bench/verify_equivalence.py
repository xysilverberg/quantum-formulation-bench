"""Cross-stack numerical equivalence validator (Rust vs. Qiskit vs. PennyLane).

Acceptance Criteria:
  - State Fidelity: F = |<psi_A | psi_B>|^2 > 1 - 1e-12
  - Max probability difference: max_x |P_A(x) - P_B(x)| < 1e-12
  - L2 amplitude error: ||psi_A - psi_B||_2 < 1e-12 (up to global phase check also logged)
  - Analytic expectation & gradient error < 1e-12 for parameterized circuit

Exports full report to `results/validation_report.json`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from pennylane_impl import (
    eval_param_and_grad as pl_param_grad,
    get_bell_state as pl_bell,
    get_grover_state as pl_grover,
    get_qft_state as pl_qft,
    has_lightning_qubit,
)
from qiskit_impl import (
    eval_param_and_grad as qk_param_grad,
    get_bell_state as qk_bell,
    get_grover_state as qk_grover,
    get_qft_state as qk_qft,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = PROJECT_ROOT / "rust_qsim" / "target" / "release" / "rust_qsim"
REPORT_PATH = PROJECT_ROOT / "results" / "validation_report.json"

FIDELITY_MIN = 1.0 - 1e-12
TOL = 1e-12

def _metrics(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    overlap = np.vdot(a, b)
    fidelity = float(abs(overlap) ** 2)
    l2_raw = float(np.linalg.norm(a - b))
    phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
    l2_aligned = float(np.linalg.norm(a - b * np.conj(phase)))
    pa = np.abs(a) ** 2
    pb = np.abs(b) ** 2
    max_prob_err = float(np.max(np.abs(pa - pb)))
    passed = (fidelity > FIDELITY_MIN) and (max_prob_err < TOL) and (l2_raw < TOL)
    return {
        "fidelity": fidelity,
        "l2_error": l2_raw,
        "l2_error_phase_aligned": l2_aligned,
        "max_prob_error": max_prob_err,
        "passed": passed,
    }

def _rust_dump(extra_args: list[str]) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        dump_path = Path(tmp.name)
    try:
        cmd = [str(RUST_BIN), *extra_args, "--dump-state", str(dump_path)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads(dump_path.read_text(encoding="utf-8"))
    finally:
        dump_path.unlink(missing_ok=True)

def _dump_to_sv(dump: dict[str, Any]) -> np.ndarray:
    return np.asarray(dump["amplitudes_re"], dtype=np.float64) + 1j * np.asarray(
        dump["amplitudes_im"], dtype=np.float64
    )

def validate_all() -> dict[str, Any]:
    if not RUST_BIN.exists():
        raise FileNotFoundError(
            f"Rust release binary not found at {RUST_BIN}. Run `cargo build --release` first."
        )

    use_lightning = has_lightning_qubit()
    pl_stacks = ["pennylane_default"] + (["pennylane_lightning"] if use_lightning else [])
    qk_stacks = ["qiskit_statevector", "qiskit_aer"]
    all_ok = True
    report: dict[str, Any] = {
        "tolerance": TOL,
        "fidelity_min": FIDELITY_MIN,
        "lightning_available": use_lightning,
        "tests": [],
    }

    def _record(name: str, states: dict[str, np.ndarray], extra: dict[str, Any] | None = None) -> None:
        nonlocal all_ok
        ref = states["rust_seq"]
        comparisons: dict[str, dict[str, Any]] = {}
        case_ok = True
        for stack_name, sv in states.items():
            if stack_name == "rust_seq":
                continue
            m = _metrics(ref, sv)
            comparisons[f"rust_seq_vs_{stack_name}"] = m
            if not m["passed"]:
                case_ok = False
        if extra and not extra.get("passed", True):
            case_ok = False
        if not case_ok:
            all_ok = False
        entry: dict[str, Any] = {
            "case": name,
            "passed": case_ok,
            "comparisons": comparisons,
        }
        if extra is not None:
            entry["analytic_check"] = extra
        report["tests"].append(entry)
        status = "PASS" if case_ok else "FAIL"
        print(f"[{status}] {name}")

    s = 1.0 / math.sqrt(2.0)
    bell_analytic = {
        (0, 0): np.array([s, 0, 0, s], dtype=np.complex128),
        (0, 1): np.array([0, s, s, 0], dtype=np.complex128),
        (1, 0): np.array([s, 0, 0, -s], dtype=np.complex128),
        (1, 1): np.array([0, s, -s, 0], dtype=np.complex128),
    }
    for (x, y), ref_analytic in bell_analytic.items():
        xy = (x << 1) | y
        states: dict[str, np.ndarray] = {
            "rust_seq": _dump_to_sv(_rust_dump(["--algo", "bell", "--bell-xy", str(xy), "--mode", "seq"])),
            "rust_par": _dump_to_sv(_rust_dump(["--algo", "bell", "--bell-xy", str(xy), "--mode", "par"])),
            "analytic": ref_analytic,
        }
        for qs in qk_stacks:
            states[qs] = qk_bell(x, y, qs)
        for ps in pl_stacks:
            states[ps] = pl_bell(x, y, ps)
        _record(f"bell_{x}{y}", states)

    for n, target in [(3, 5), (4, 11), (6, 42)]:
        states = {
            "rust_seq": _dump_to_sv(
                _rust_dump(["--algo", "grover", "--qubits", str(n), "--target", str(target), "--mode", "seq"])
            ),
            "rust_par": _dump_to_sv(
                _rust_dump(["--algo", "grover", "--qubits", str(n), "--target", str(target), "--mode", "par"])
            ),
        }
        for qs in qk_stacks:
            states[qs] = qk_grover(n, target, qs)
        for ps in pl_stacks:
            states[ps] = pl_grover(n, target, ps)

        dim = 1 << n
        r = int(math.floor((math.pi / 4.0) * math.sqrt(dim)))
        theta = 2.0 * math.asin(math.sqrt(1.0 / dim))
        p_analytic = math.sin((2 * r + 1) * 0.5 * theta) ** 2
        p_rust = float(abs(states["rust_seq"][target]) ** 2)
        err = abs(p_rust - p_analytic)
        _record(
            f"grover_n{n}_target{target}",
            states,
            extra={
                "iterations": r,
                "p_target_analytic": p_analytic,
                "p_target_rust": p_rust,
                "abs_error": err,
                "passed": err < TOL,
            },
        )

    for n, init_state in [(2, 1), (4, 5), (6, 19)]:
        dim = 1 << n
        e_j = np.zeros(dim, dtype=np.complex128)
        e_j[init_state] = 1.0
        fft_ref = np.fft.ifft(e_j, norm="ortho")

        states = {
            "rust_seq": _dump_to_sv(
                _rust_dump(["--algo", "qft", "--qubits", str(n), "--init-state", str(init_state), "--mode", "seq"])
            ),
            "rust_par": _dump_to_sv(
                _rust_dump(["--algo", "qft", "--qubits", str(n), "--init-state", str(init_state), "--mode", "par"])
            ),
            "numpy_ifft": fft_ref,
        }
        for qs in qk_stacks:
            states[qs] = qk_qft(n, init_state, qs)
        for ps in pl_stacks:
            states[ps] = pl_qft(n, init_state, ps)
        _record(f"qft_n{n}_init{init_state}", states)

    for theta in [0.0, math.pi / 4.0, math.pi / 2.0, 1.234, math.pi, 5.1]:
        r_seq = _rust_dump(["--algo", "param-grad", "--theta", repr(theta), "--mode", "seq"])
        r_par = _rust_dump(["--algo", "param-grad", "--theta", repr(theta), "--mode", "par"])
        states = {
            "rust_seq": _dump_to_sv(r_seq),
            "rust_par": _dump_to_sv(r_par),
            "analytic": np.array(
                [math.cos(0.5 * theta), 0.0, 0.0, math.sin(0.5 * theta)], dtype=np.complex128
            ),
        }
        grad_checks: dict[str, Any] = {}
        exp_e_zz = 1.0
        exp_g_zz = 0.0
        exp_e_z0 = math.cos(theta)
        exp_g_z0 = -math.sin(theta)

        def _check_vals(label: str, d: dict[str, Any]) -> bool:
            errs = {
                "e_zz_err": abs(float(d["e_zz"]) - exp_e_zz),
                "grad_zz_err": abs(float(d["grad_zz"]) - exp_g_zz),
                "e_z0_err": abs(float(d["e_z0"]) - exp_e_z0),
                "grad_z0_err": abs(float(d["grad_z0"]) - exp_g_z0),
            }
            ok = all(v < TOL for v in errs.values())
            grad_checks[label] = {**errs, "passed": ok}
            return ok

        grad_ok = _check_vals("rust_seq", r_seq) and _check_vals("rust_par", r_par)
        for qs in qk_stacks:
            qd = qk_param_grad(theta, qs)
            states[qs] = qd["statevector"]
            grad_ok = _check_vals(qs, qd) and grad_ok
        for ps in pl_stacks:
            pd = pl_param_grad(theta, ps)
            states[ps] = pd["statevector"]
            grad_ok = _check_vals(ps, pd) and grad_ok

        _record(
            f"param_grad_theta_{theta:.3f}",
            states,
            extra={"passed": grad_ok, "gradients": grad_checks},
        )

    report["all_passed"] = all_ok
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved validation report to {REPORT_PATH}")
    print(f"Overall status: {'ALL PASSED' if all_ok else 'FAILED'}")
    return report

if __name__ == "__main__":
    rep = validate_all()
    sys.exit(0 if rep["all_passed"] else 1)
