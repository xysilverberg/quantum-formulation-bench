use std::f64::consts::{FRAC_PI_2, PI};

use serde::Serialize;

use crate::{gates, StateVector};

#[derive(Debug, Clone, Serialize)]
pub struct ParamGradResult {
    pub theta: f64,
    pub e_zz: f64,
    pub grad_zz: f64,
    pub e_z0: f64,
    pub grad_z0: f64,
}

#[inline]
pub fn exec_bell_state(sv: &mut StateVector) {
    debug_assert_eq!(sv.num_qubits, 2);
    gates::h(sv, 0);
    gates::cnot(sv, 0, 1);
}

pub fn run_bell_state(x: u8, y: u8, parallel: bool) -> StateVector {
    assert!(x <= 1 && y <= 1, "Bell state indices x, y must be 0 or 1");
    let basis = ((x as usize) << 1) | (y as usize);
    let mut sv = StateVector::from_basis_state(2, basis, parallel);
    exec_bell_state(&mut sv);
    sv
}

#[inline]
pub fn grover_iterations(n: usize) -> usize {
    let n_dim = (1usize << n) as f64;
    ((PI / 4.0) * n_dim.sqrt()).floor() as usize
}

pub fn exec_grover(sv: &mut StateVector, target: usize) {
    let n = sv.num_qubits;
    let dim = sv.dim();
    assert!(
        target < dim,
        "Grover target {} out of bounds for {} qubits",
        target,
        n
    );

    let all_qubits: Vec<usize> = (0..n).collect();
    let zero_bits: Vec<usize> = (0..n)
        .filter(|&q| ((target >> (n - 1 - q)) & 1) == 0)
        .collect();
    let iters = grover_iterations(n);

    for q in 0..n {
        gates::h(sv, q);
    }

    for _ in 0..iters {

        for &q in &zero_bits {
            gates::x(sv, q);
        }
        gates::mcz(sv, &all_qubits);
        for &q in &zero_bits {
            gates::x(sv, q);
        }

        for q in 0..n {
            gates::h(sv, q);
        }
        for q in 0..n {
            gates::x(sv, q);
        }
        gates::mcz(sv, &all_qubits);
        for q in 0..n {
            gates::x(sv, q);
        }
        for q in 0..n {
            gates::h(sv, q);
        }
    }
}

pub fn run_grover(n: usize, target: usize, parallel: bool) -> StateVector {
    let mut sv = StateVector::new(n, parallel);
    exec_grover(&mut sv, target);
    sv
}

pub fn exec_qft(sv: &mut StateVector) {
    let n = sv.num_qubits;
    for j in 0..n {
        gates::h(sv, j);
        for m in (j + 1)..n {

            let phi = PI / (1u64 << (m - j)) as f64;
            gates::cphase(sv, m, j, phi);
        }
    }

    for j in 0..(n / 2) {
        gates::swap(sv, j, n - 1 - j);
    }
}

pub fn run_qft(n: usize, init_state: usize, parallel: bool) -> StateVector {
    let mut sv = StateVector::from_basis_state(n, init_state, parallel);
    exec_qft(&mut sv);
    sv
}

#[inline]
pub fn exec_param_circuit(sv: &mut StateVector, theta: f64) {
    debug_assert_eq!(sv.num_qubits, 2);
    gates::ry(sv, 0, theta);
    gates::cnot(sv, 0, 1);
}

pub fn eval_param_circuit(theta: f64, parallel: bool) -> (StateVector, f64, f64) {
    let mut sv = StateVector::new(2, parallel);
    exec_param_circuit(&mut sv, theta);
    let e_zz = sv.expectation_z(&[0, 1]);
    let e_z0 = sv.expectation_z(&[0]);
    (sv, e_zz, e_z0)
}

pub fn run_param_grad(theta: f64, parallel: bool) -> ParamGradResult {
    let (_, e_zz, e_z0) = eval_param_circuit(theta, parallel);
    let (_, e_zz_p, e_z0_p) = eval_param_circuit(theta + FRAC_PI_2, parallel);
    let (_, e_zz_m, e_z0_m) = eval_param_circuit(theta - FRAC_PI_2, parallel);
    ParamGradResult {
        theta,
        e_zz,
        grad_zz: 0.5 * (e_zz_p - e_zz_m),
        e_z0,
        grad_z0: 0.5 * (e_z0_p - e_z0_m),
    }
}

pub fn run_param_grad_loop(sv: &mut StateVector, steps: usize, theta0: f64) -> (f64, f64) {
    let mut theta = theta0;
    let mut last_e = 0.0;
    let mut last_g = 0.0;
    let lr = 0.05;
    for _ in 0..steps {
        sv.reset();
        exec_param_circuit(sv, theta);
        let e_zz = sv.expectation_z(&[0, 1]);
        let e_z0 = sv.expectation_z(&[0]);

        sv.reset();
        exec_param_circuit(sv, theta + FRAC_PI_2);
        let ep = sv.expectation_z(&[0, 1]) + sv.expectation_z(&[0]);

        sv.reset();
        exec_param_circuit(sv, theta - FRAC_PI_2);
        let em = sv.expectation_z(&[0, 1]) + sv.expectation_z(&[0]);

        last_e = e_zz + e_z0;
        last_g = 0.5 * (ep - em);
        theta -= lr * last_g;
    }
    (last_e, last_g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;
    use std::f64::consts::FRAC_1_SQRT_2;

    const TOL: f64 = 1e-12;

    fn assert_state_close(a: &StateVector, b: &StateVector, tol: f64) {
        assert_eq!(a.amplitudes.len(), b.amplitudes.len());
        let mut max_diff = 0.0f64;
        for (x, y) in a.amplitudes.iter().zip(b.amplitudes.iter()) {
            let d = (*x - *y).norm();
            if d > max_diff {
                max_diff = d;
            }
        }
        assert!(max_diff < tol, "max amplitude diff {} >= {}", max_diff, tol);
    }

    fn assert_unitary_2x2(u: [[Complex64; 2]; 2]) {
        for r in 0..2 {
            for c in 0..2 {
                let val = u[0][r].conj() * u[0][c] + u[1][r].conj() * u[1][c];
                let expected = if r == c {
                    Complex64::new(1.0, 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
                assert!((val - expected).norm() < TOL);
            }
        }
    }

    #[test]
    fn test_single_qubit_unitarity_and_kernels() {
        for u in [
            gates::mat_i(),
            gates::mat_x(),
            gates::mat_y(),
            gates::mat_z(),
            gates::mat_h(),
            gates::mat_s(),
            gates::mat_t(),
            gates::mat_ry(1.234),
            gates::mat_phase(0.777),
        ] {
            assert_unitary_2x2(u);
        }

        let mut sv1 = StateVector::new(4, false);
        let mut sv2 = StateVector::new(4, false);
        for q in 0..4 {
            gates::h(&mut sv1, q);
            sv2.apply_single_qubit_gate(q, gates::mat_h());
        }
        gates::ry(&mut sv1, 1, 0.85);
        sv2.apply_single_qubit_gate(1, gates::mat_ry(0.85));
        gates::t(&mut sv1, 2);
        sv2.apply_single_qubit_gate(2, gates::mat_t());
        gates::s(&mut sv1, 3);
        sv2.apply_single_qubit_gate(3, gates::mat_s());
        gates::y(&mut sv1, 0);
        sv2.apply_single_qubit_gate(0, gates::mat_y());
        gates::x(&mut sv1, 2);
        sv2.apply_single_qubit_gate(2, gates::mat_x());
        gates::z(&mut sv1, 1);
        sv2.apply_single_qubit_gate(1, gates::mat_z());

        assert!((sv1.norm_sq() - 1.0).abs() < TOL);
        assert_state_close(&sv1, &sv2, TOL);
    }

    #[test]
    fn test_swap_3cnot_equivalence() {
        let mut sv_swap = StateVector::from_basis_state(4, 0b1010, false);
        let mut sv_3cnot = sv_swap.clone();
        gates::h(&mut sv_swap, 0);
        gates::ry(&mut sv_swap, 3, 0.9);
        gates::h(&mut sv_3cnot, 0);
        gates::ry(&mut sv_3cnot, 3, 0.9);

        gates::swap(&mut sv_swap, 0, 3);
        gates::cnot(&mut sv_3cnot, 0, 3);
        gates::cnot(&mut sv_3cnot, 3, 0);
        gates::cnot(&mut sv_3cnot, 0, 3);
        assert_state_close(&sv_swap, &sv_3cnot, TOL);
    }

    #[test]
    fn test_all_four_bell_states() {
        let s = FRAC_1_SQRT_2;
        let expected = [
            (0, 0, [s, 0.0, 0.0, s]),
            (0, 1, [0.0, s, s, 0.0]),
            (1, 0, [s, 0.0, 0.0, -s]),
            (1, 1, [0.0, s, -s, 0.0]),
        ];
        for (x, y, exp) in expected {
            let sv = run_bell_state(x, y, false);
            assert!((sv.norm_sq() - 1.0).abs() < TOL);
            for (i, &e) in exp.iter().enumerate() {
                assert!((sv.amplitudes[i] - Complex64::new(e, 0.0)).norm() < TOL);
            }
        }
    }

    #[test]
    fn test_grover_analytic_probability() {
        for (n, target) in [(2usize, 3usize), (3, 5), (4, 11), (6, 42)] {
            let sv = run_grover(n, target, false);
            let sv_par = run_grover(n, target, true);
            assert_state_close(&sv, &sv_par, TOL);
            assert!((sv.norm_sq() - 1.0).abs() < TOL);

            let n_dim = (1usize << n) as f64;
            let r = grover_iterations(n) as f64;
            let theta = 2.0 * (1.0 / n_dim).sqrt().asin();
            let p_expected = ((2.0 * r + 1.0) * 0.5 * theta).sin().powi(2);
            let p_actual = sv.amplitudes[target].norm_sqr();
            assert!(
                (p_actual - p_expected).abs() < TOL,
                "Grover n={}: expected P={}, got {}",
                n,
                p_expected,
                p_actual
            );
        }
    }

    #[test]
    fn test_qft_matches_analytic_dft() {
        for (n, init) in [(2usize, 1usize), (4, 5), (6, 19)] {
            let sv = run_qft(n, init, false);
            let sv_par = run_qft(n, init, true);
            assert_state_close(&sv, &sv_par, TOL);
            assert!((sv.norm_sq() - 1.0).abs() < TOL);

            let dim = 1usize << n;
            let norm = (dim as f64).sqrt();
            for k in 0..dim {
                let angle = 2.0 * PI * (init as f64) * (k as f64) / (dim as f64);
                let expected = Complex64::from_polar(1.0 / norm, angle);
                assert!(
                    (sv.amplitudes[k] - expected).norm() < TOL,
                    "QFT n={}, init={}, k={}: diff={}",
                    n,
                    init,
                    k,
                    (sv.amplitudes[k] - expected).norm()
                );
            }
        }
    }

    #[test]
    fn test_param_grad_matches_analytic() {
        for &theta in &[0.0, 0.37, PI / 4.0, PI / 2.0, 1.234, PI, 5.1] {
            let res = run_param_grad(theta, false);
            assert!((res.e_zz - 1.0).abs() < TOL);
            assert!(res.grad_zz.abs() < TOL);
            assert!((res.e_z0 - theta.cos()).abs() < TOL);
            assert!((res.grad_z0 - (-theta.sin())).abs() < TOL);
        }
    }

    #[test]
    fn test_seq_vs_par_large_statevector() {
        let mut sv_seq = StateVector::from_basis_state(12, 1337, false);
        let mut sv_par = StateVector::from_basis_state(12, 1337, true);
        exec_qft(&mut sv_seq);
        exec_qft(&mut sv_par);
        assert_state_close(&sv_seq, &sv_par, TOL);

        let mut g_seq = StateVector::new(12, false);
        let mut g_par = StateVector::new(12, true);
        exec_grover(&mut g_seq, 2025);
        exec_grover(&mut g_par, 2025);
        assert_state_close(&g_seq, &g_par, TOL);
    }
}
