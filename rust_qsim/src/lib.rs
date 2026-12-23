use num_complex::Complex64;
use rayon::prelude::*;

pub mod algorithms;
pub mod gates;

#[derive(Debug, Clone)]
pub struct StateVector {

    pub num_qubits: usize,

    pub amplitudes: Vec<Complex64>,

    pub parallel: bool,
}

#[allow(dead_code)]
pub trait QuantumBackend {
    fn num_qubits(&self) -> usize;
    fn apply_single_qubit_gate(&mut self, qubit: usize, u: [[Complex64; 2]; 2]);
    fn apply_cnot(&mut self, control: usize, target: usize);
    fn apply_cphase(&mut self, control: usize, target: usize, phi: f64);
    fn apply_mcz(&mut self, qubits: &[usize]);
    fn apply_swap(&mut self, q1: usize, q2: usize);
}

impl QuantumBackend for StateVector {
    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn apply_single_qubit_gate(&mut self, qubit: usize, u: [[Complex64; 2]; 2]) {
        StateVector::apply_single_qubit_gate(self, qubit, u);
    }

    fn apply_cnot(&mut self, control: usize, target: usize) {
        StateVector::apply_cnot(self, control, target);
    }

    fn apply_cphase(&mut self, control: usize, target: usize, phi: f64) {
        StateVector::apply_cphase(self, control, target, phi);
    }

    fn apply_mcz(&mut self, qubits: &[usize]) {
        StateVector::apply_mcz(self, qubits);
    }

    fn apply_swap(&mut self, q1: usize, q2: usize) {
        StateVector::apply_swap(self, q1, q2);
    }
}

const PAR_MIN_DIM: usize = 1 << 10;

impl StateVector {

    pub fn new(num_qubits: usize, parallel: bool) -> Self {
        let dim = 1usize
            .checked_shl(num_qubits as u32)
            .expect("num_qubits overflowed usize");
        let mut amplitudes = vec![Complex64::new(0.0, 0.0); dim];
        amplitudes[0] = Complex64::new(1.0, 0.0);
        Self {
            num_qubits,
            amplitudes,
            parallel,
        }
    }

    pub fn from_basis_state(num_qubits: usize, basis_idx: usize, parallel: bool) -> Self {
        let mut sv = Self::new(num_qubits, parallel);
        sv.set_basis_state(basis_idx);
        sv
    }

    pub fn set_basis_state(&mut self, basis_idx: usize) {
        assert!(
            basis_idx < self.amplitudes.len(),
            "basis_idx {} out of bounds for {} qubits",
            basis_idx,
            self.num_qubits
        );
        self.amplitudes.fill(Complex64::new(0.0, 0.0));
        self.amplitudes[basis_idx] = Complex64::new(1.0, 0.0);
    }

    pub fn reset(&mut self) {
        self.set_basis_state(0);
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.amplitudes.len()
    }

    #[inline]
    pub fn bitmask(&self, qubit: usize) -> usize {
        debug_assert!(
            qubit < self.num_qubits,
            "qubit {} out of bounds for {} qubits",
            qubit,
            self.num_qubits
        );
        1usize << (self.num_qubits - 1 - qubit)
    }

    pub fn apply_single_qubit_gate(&mut self, qubit: usize, u: [[Complex64; 2]; 2]) {
        let bit = self.bitmask(qubit);
        let block = bit << 1;
        let dim = self.amplitudes.len();
        let u00 = u[0][0];
        let u01 = u[0][1];
        let u10 = u[1][0];
        let u11 = u[1][1];

        if self.parallel && dim >= PAR_MIN_DIM {
            let num_blocks = dim / block;
            if num_blocks >= rayon::current_num_threads() * 2 {

                self.amplitudes
                    .par_chunks_exact_mut(block)
                    .for_each(|chunk| {
                        let (lo, hi) = chunk.split_at_mut(bit);
                        for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                            let x0 = *a0;
                            let x1 = *a1;
                            *a0 = u00 * x0 + u01 * x1;
                            *a1 = u10 * x0 + u11 * x1;
                        }
                    });
            } else {

                for chunk in self.amplitudes.chunks_exact_mut(block) {
                    let (lo, hi) = chunk.split_at_mut(bit);
                    lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(|(a0, a1)| {
                        let x0 = *a0;
                        let x1 = *a1;
                        *a0 = u00 * x0 + u01 * x1;
                        *a1 = u10 * x0 + u11 * x1;
                    });
                }
            }
        } else {
            for chunk in self.amplitudes.chunks_exact_mut(block) {
                let (lo, hi) = chunk.split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    let x0 = *a0;
                    let x1 = *a1;
                    *a0 = u00 * x0 + u01 * x1;
                    *a1 = u10 * x0 + u11 * x1;
                }
            }
        }
    }

    #[inline]
    pub fn apply_pair_kernel<F>(&mut self, qubit: usize, f: F)
    where
        F: Fn(&mut Complex64, &mut Complex64) + Sync + Send,
    {
        let bit = self.bitmask(qubit);
        let block = bit << 1;
        let dim = self.amplitudes.len();

        if self.parallel && dim >= PAR_MIN_DIM {
            let num_blocks = dim / block;
            if num_blocks >= rayon::current_num_threads() * 2 {
                self.amplitudes
                    .par_chunks_exact_mut(block)
                    .for_each(|chunk| {
                        let (lo, hi) = chunk.split_at_mut(bit);
                        for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                            f(a0, a1);
                        }
                    });
            } else {
                for chunk in self.amplitudes.chunks_exact_mut(block) {
                    let (lo, hi) = chunk.split_at_mut(bit);
                    lo.par_iter_mut()
                        .zip(hi.par_iter_mut())
                        .for_each(|(a0, a1)| f(a0, a1));
                }
            }
        } else {
            for chunk in self.amplitudes.chunks_exact_mut(block) {
                let (lo, hi) = chunk.split_at_mut(bit);
                for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                    f(a0, a1);
                }
            }
        }
    }

    pub fn apply_cnot(&mut self, control: usize, target: usize) {
        assert_ne!(control, target, "CNOT control and target must differ");
        let c_mask = self.bitmask(control);
        let t_mask = self.bitmask(target);
        let block = t_mask << 1;
        let dim = self.amplitudes.len();

        if self.parallel && dim >= PAR_MIN_DIM {
            let num_blocks = dim / block;
            if num_blocks >= rayon::current_num_threads() * 2 {
                self.amplitudes
                    .par_chunks_exact_mut(block)
                    .enumerate()
                    .for_each(|(b, chunk)| {
                        let base = b * block;
                        let (lo, hi) = chunk.split_at_mut(t_mask);
                        if (base & c_mask) != 0 {
                            for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                                std::mem::swap(a0, a1);
                            }
                        } else if c_mask < t_mask {
                            for (j, (a0, a1)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                                if (j & c_mask) != 0 {
                                    std::mem::swap(a0, a1);
                                }
                            }
                        }
                    });
            } else {
                for (b, chunk) in self.amplitudes.chunks_exact_mut(block).enumerate() {
                    let base = b * block;
                    let (lo, hi) = chunk.split_at_mut(t_mask);
                    if (base & c_mask) != 0 {
                        lo.par_iter_mut()
                            .zip(hi.par_iter_mut())
                            .for_each(|(a0, a1)| std::mem::swap(a0, a1));
                    } else if c_mask < t_mask {
                        lo.par_iter_mut()
                            .zip(hi.par_iter_mut())
                            .enumerate()
                            .for_each(|(j, (a0, a1))| {
                                if (j & c_mask) != 0 {
                                    std::mem::swap(a0, a1);
                                }
                            });
                    }
                }
            }
        } else {
            for (b, chunk) in self.amplitudes.chunks_exact_mut(block).enumerate() {
                let base = b * block;
                let (lo, hi) = chunk.split_at_mut(t_mask);
                if (base & c_mask) != 0 {
                    for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                        std::mem::swap(a0, a1);
                    }
                } else if c_mask < t_mask {
                    for (j, (a0, a1)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                        if (j & c_mask) != 0 {
                            std::mem::swap(a0, a1);
                        }
                    }
                }
            }
        }
    }

    pub fn apply_cz(&mut self, q1: usize, q2: usize) {
        assert_ne!(q1, q2, "CZ qubits must differ");
        let mask = self.bitmask(q1) | self.bitmask(q2);
        let dim = self.amplitudes.len();

        if self.parallel && dim >= PAR_MIN_DIM {
            self.amplitudes.par_iter_mut().enumerate().for_each(|(i, a)| {
                if (i & mask) == mask {
                    *a = -*a;
                }
            });
        } else {
            for (i, a) in self.amplitudes.iter_mut().enumerate() {
                if (i & mask) == mask {
                    *a = -*a;
                }
            }
        }
    }

    pub fn apply_cphase(&mut self, control: usize, target: usize, phi: f64) {
        assert_ne!(control, target, "CPhase qubits must differ");
        let mask = self.bitmask(control) | self.bitmask(target);
        let factor = Complex64::from_polar(1.0, phi);
        let dim = self.amplitudes.len();

        if self.parallel && dim >= PAR_MIN_DIM {
            self.amplitudes.par_iter_mut().enumerate().for_each(|(i, a)| {
                if (i & mask) == mask {
                    *a *= factor;
                }
            });
        } else {
            for (i, a) in self.amplitudes.iter_mut().enumerate() {
                if (i & mask) == mask {
                    *a *= factor;
                }
            }
        }
    }

    pub fn apply_mcz(&mut self, qubits: &[usize]) {
        assert!(!qubits.is_empty(), "MCZ requires at least one qubit");
        let mut mask = 0usize;
        for &q in qubits {
            mask |= self.bitmask(q);
        }
        let dim = self.amplitudes.len();

        if mask == dim - 1 {
            self.amplitudes[dim - 1] = -self.amplitudes[dim - 1];
            return;
        }

        if self.parallel && dim >= PAR_MIN_DIM {
            self.amplitudes.par_iter_mut().enumerate().for_each(|(i, a)| {
                if (i & mask) == mask {
                    *a = -*a;
                }
            });
        } else {
            for (i, a) in self.amplitudes.iter_mut().enumerate() {
                if (i & mask) == mask {
                    *a = -*a;
                }
            }
        }
    }

    pub fn apply_swap(&mut self, q1: usize, q2: usize) {
        if q1 == q2 {
            return;
        }
        let m1 = self.bitmask(q1);
        let m2 = self.bitmask(q2);
        let swap_mask = m1 ^ m2;
        let dim = self.amplitudes.len();

        if self.parallel && dim >= PAR_MIN_DIM {
            let (hi_m, lo_m) = if m1 > m2 { (m1, m2) } else { (m2, m1) };
            let block = hi_m << 1;
            let num_blocks = dim / block;
            if num_blocks >= rayon::current_num_threads() * 2 {
                self.amplitudes
                    .par_chunks_exact_mut(block)
                    .for_each(|chunk| {
                        let (lo, hi) = chunk.split_at_mut(hi_m);
                        for j in 0..hi_m {
                            if (j & lo_m) != 0 {

                                std::mem::swap(&mut lo[j], &mut hi[j ^ lo_m]);
                            }
                        }
                    });
            } else {
                for chunk in self.amplitudes.chunks_exact_mut(block) {
                    let (lo, hi) = chunk.split_at_mut(hi_m);
                    let mut hi_chunks: Vec<_> = hi.chunks_exact_mut(lo_m).collect();
                    let lo_chunks: Vec<_> = lo.chunks_exact_mut(lo_m).collect();

                    let pair_count = lo_chunks.len() / 2;
                    let mut lo_iter = lo_chunks.into_iter();
                    let mut hi_iter = hi_chunks.iter_mut();
                    let mut pairs = Vec::with_capacity(pair_count);
                    for _ in 0..pair_count {
                        let _lo_0 = lo_iter.next().unwrap();
                        let lo_1 = lo_iter.next().unwrap();
                        let hi_0 = hi_iter.next().unwrap();
                        let _hi_1 = hi_iter.next().unwrap();
                        pairs.push((lo_1, hi_0));
                    }
                    pairs.into_par_iter().for_each(|(a, b)| {
                        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                            std::mem::swap(x, y);
                        }
                    });
                }
            }
        } else {
            for i in 0..dim {
                if (i & m1) == 0 && (i & m2) != 0 {
                    self.amplitudes.swap(i, i ^ swap_mask);
                }
            }
        }
    }

    pub fn probabilities(&self) -> Vec<f64> {
        if self.parallel && self.amplitudes.len() >= PAR_MIN_DIM {
            self.amplitudes.par_iter().map(|a| a.norm_sqr()).collect()
        } else {
            self.amplitudes.iter().map(|a| a.norm_sqr()).collect()
        }
    }

    pub fn norm_sq(&self) -> f64 {
        if self.parallel && self.amplitudes.len() >= PAR_MIN_DIM {
            self.amplitudes.par_iter().map(|a| a.norm_sqr()).sum()
        } else {
            self.amplitudes.iter().map(|a| a.norm_sqr()).sum()
        }
    }

    pub fn expectation_z(&self, qubits: &[usize]) -> f64 {
        let mut z_mask = 0usize;
        for &q in qubits {
            z_mask |= self.bitmask(q);
        }
        let eval_term = |(i, a): (usize, &Complex64)| {
            let sign = if (i & z_mask).count_ones() & 1 == 0 {
                1.0
            } else {
                -1.0
            };
            sign * a.norm_sqr()
        };
        if self.parallel && self.amplitudes.len() >= PAR_MIN_DIM {
            self.amplitudes
                .par_iter()
                .enumerate()
                .map(eval_term)
                .sum()
        } else {
            self.amplitudes.iter().enumerate().map(eval_term).sum()
        }
    }
}
