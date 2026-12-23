use num_complex::Complex64;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI};

use crate::StateVector;

pub fn mat_i() -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ]
}

pub fn mat_x() -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ]
}

pub fn mat_y() -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, -1.0)],
        [Complex64::new(0.0, 1.0), Complex64::new(0.0, 0.0)],
    ]
}

pub fn mat_z() -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
    ]
}

pub fn mat_h() -> [[Complex64; 2]; 2] {
    let s = FRAC_1_SQRT_2;
    [
        [Complex64::new(s, 0.0), Complex64::new(s, 0.0)],
        [Complex64::new(s, 0.0), Complex64::new(-s, 0.0)],
    ]
}

pub fn mat_s() -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 1.0)],
    ]
}

pub fn mat_t() -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::from_polar(1.0, FRAC_PI_4)],
    ]
}

pub fn mat_ry(theta: f64) -> [[Complex64; 2]; 2] {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    [
        [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
        [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
    ]
}

pub fn mat_phase(phi: f64) -> [[Complex64; 2]; 2] {
    [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::from_polar(1.0, phi)],
    ]
}

#[inline]
pub fn h(sv: &mut StateVector, qubit: usize) {
    let s = FRAC_1_SQRT_2;
    sv.apply_pair_kernel(qubit, move |a0, a1| {
        let x0 = *a0;
        let x1 = *a1;
        *a0 = (x0 + x1) * s;
        *a1 = (x0 - x1) * s;
    });
}

#[inline]
pub fn x(sv: &mut StateVector, qubit: usize) {
    sv.apply_pair_kernel(qubit, |a0, a1| {
        std::mem::swap(a0, a1);
    });
}

#[inline]
pub fn y(sv: &mut StateVector, qubit: usize) {
    sv.apply_pair_kernel(qubit, |a0, a1| {
        let x0 = *a0;
        let x1 = *a1;

        *a0 = Complex64::new(x1.im, -x1.re);

        *a1 = Complex64::new(-x0.im, x0.re);
    });
}

#[inline]
pub fn z(sv: &mut StateVector, qubit: usize) {
    sv.apply_pair_kernel(qubit, |_a0, a1| {
        *a1 = -*a1;
    });
}

#[inline]
pub fn s(sv: &mut StateVector, qubit: usize) {
    sv.apply_pair_kernel(qubit, |_a0, a1| {
        let x1 = *a1;
        *a1 = Complex64::new(-x1.im, x1.re);
    });
}

#[inline]
pub fn t(sv: &mut StateVector, qubit: usize) {
    phase(sv, qubit, FRAC_PI_4);
}

#[inline]
pub fn phase(sv: &mut StateVector, qubit: usize, phi: f64) {
    let f = Complex64::from_polar(1.0, phi);
    sv.apply_pair_kernel(qubit, move |_a0, a1| {
        *a1 *= f;
    });
}

#[inline]
pub fn rk(sv: &mut StateVector, qubit: usize, k: u32) {
    let phi = 2.0 * PI / (1u64 << k) as f64;
    phase(sv, qubit, phi);
}

#[inline]
pub fn ry(sv: &mut StateVector, qubit: usize, theta: f64) {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    sv.apply_pair_kernel(qubit, move |a0, a1| {
        let x0 = *a0;
        let x1 = *a1;
        *a0 = x0 * c - x1 * s;
        *a1 = x0 * s + x1 * c;
    });
}

#[inline]
pub fn cnot(sv: &mut StateVector, control: usize, target: usize) {
    sv.apply_cnot(control, target);
}

#[inline]
pub fn cz(sv: &mut StateVector, q1: usize, q2: usize) {
    sv.apply_cz(q1, q2);
}

#[inline]
pub fn cphase(sv: &mut StateVector, control: usize, target: usize, phi: f64) {
    sv.apply_cphase(control, target, phi);
}

#[inline]
pub fn mcz(sv: &mut StateVector, qubits: &[usize]) {
    sv.apply_mcz(qubits);
}

#[inline]
pub fn swap(sv: &mut StateVector, q1: usize, q2: usize) {
    sv.apply_swap(q1, q2);
}
