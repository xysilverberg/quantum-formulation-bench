use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use serde::Serialize;

use rust_qsim::algorithms::{
    eval_param_circuit, exec_bell_state, exec_grover, exec_qft, run_bell_state, run_grover,
    run_param_grad, run_param_grad_loop, run_qft,
};
use rust_qsim::StateVector;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Algo {
    Bell,
    Grover,
    Qft,
    ParamGrad,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum Mode {
    Seq,
    Par,
}

#[derive(Parser, Debug)]
#[command(
    name = "rust_qsim",
    about = "Pure Rust bitwise statevector simulator benchmark & verification CLI"
)]
struct Args {

    #[arg(long, value_enum)]
    algo: Algo,

    #[arg(long, default_value_t = 2)]
    qubits: usize,

    #[arg(long, default_value_t = 0)]
    target: usize,

    #[arg(long, default_value_t = 0)]
    init_state: usize,

    #[arg(long, default_value_t = 0)]
    bell_xy: u8,

    #[arg(long, default_value_t = 1.234)]
    theta: f64,

    #[arg(long, default_value_t = 1)]
    steps: usize,

    #[arg(long, default_value_t = 5)]
    runs: usize,

    #[arg(long, default_value_t = 2)]
    warmup: usize,

    #[arg(long, value_enum, default_value_t = Mode::Seq)]
    mode: Mode,

    #[arg(long)]
    out_csv: Option<PathBuf>,

    #[arg(long)]
    dump_state: Option<PathBuf>,
}

#[derive(Serialize)]
struct StateDump {
    algorithm: String,
    stack: String,
    num_qubits: usize,
    amplitudes_re: Vec<f64>,
    amplitudes_im: Vec<f64>,
    probabilities: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    e_zz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grad_zz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    e_z0: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    grad_z0: Option<f64>,
}

fn read_peak_rss_mb() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = s.len() / 2;
    if s.len() % 2 == 0 {
        0.5 * (s[mid - 1] + s[mid])
    } else {
        s[mid]
    }
}

fn std_dev(xs: &[f64]) -> f64 {
    if xs.len() <= 1 {
        return 0.0;
    }
    let m = mean(xs);
    let var = xs.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    var.sqrt()
}

fn main() {
    let args = Args::parse();
    let parallel = matches!(args.mode, Mode::Par);
    let stack = if parallel { "rust_par" } else { "rust_seq" };

    if let Some(dump_path) = &args.dump_state {
        let (algo_name, sv, e_zz, grad_zz, e_z0, grad_z0) = match args.algo {
            Algo::Bell => {
                let x = (args.bell_xy >> 1) & 1;
                let y = args.bell_xy & 1;
                (
                    "bell".to_string(),
                    run_bell_state(x, y, parallel),
                    None,
                    None,
                    None,
                    None,
                )
            }
            Algo::Grover => (
                "grover".to_string(),
                run_grover(args.qubits, args.target, parallel),
                None,
                None,
                None,
                None,
            ),
            Algo::Qft => (
                "qft".to_string(),
                run_qft(args.qubits, args.init_state, parallel),
                None,
                None,
                None,
                None,
            ),
            Algo::ParamGrad => {
                let (sv, _, _) = eval_param_circuit(args.theta, parallel);
                let g = run_param_grad(args.theta, parallel);
                (
                    "param_grad".to_string(),
                    sv,
                    Some(g.e_zz),
                    Some(g.grad_zz),
                    Some(g.e_z0),
                    Some(g.grad_z0),
                )
            }
        };

        let dump = StateDump {
            algorithm: algo_name,
            stack: stack.to_string(),
            num_qubits: sv.num_qubits,
            amplitudes_re: sv.amplitudes.iter().map(|a| a.re).collect(),
            amplitudes_im: sv.amplitudes.iter().map(|a| a.im).collect(),
            probabilities: sv.probabilities(),
            e_zz,
            grad_zz,
            e_z0,
            grad_z0,
        };
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("failed to create dump parent directory");
            }
        }
        let json = serde_json::to_string(&dump).expect("failed to serialize state dump");
        fs::write(dump_path, json).expect("failed to write dump file");
        return;
    }

    let (algo_label, n_qubits): (String, usize) = match args.algo {
        Algo::Bell => ("bell".to_string(), 2),
        Algo::Grover => ("grover".to_string(), args.qubits),
        Algo::Qft => ("qft".to_string(), args.qubits),
        Algo::ParamGrad => (format!("param_grad_{}", args.steps), 2),
    };

    let run_once = || -> (f64, f64) {
        match args.algo {
            Algo::Bell => {
                let basis = (args.bell_xy & 0b11) as usize;
                let t0 = Instant::now();
                let mut sv = StateVector::from_basis_state(2, basis, parallel);
                let t1 = Instant::now();
                exec_bell_state(&mut sv);
                let t2 = Instant::now();
                std::hint::black_box(sv.amplitudes[0]);
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                )
            }
            Algo::Grover => {
                let t0 = Instant::now();
                let mut sv = StateVector::new(args.qubits, parallel);
                let t1 = Instant::now();
                exec_grover(&mut sv, args.target);
                let t2 = Instant::now();
                std::hint::black_box(sv.amplitudes[args.target]);
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                )
            }
            Algo::Qft => {
                let t0 = Instant::now();
                let mut sv = StateVector::from_basis_state(args.qubits, args.init_state, parallel);
                let t1 = Instant::now();
                exec_qft(&mut sv);
                let t2 = Instant::now();
                std::hint::black_box(sv.amplitudes[0]);
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                )
            }
            Algo::ParamGrad => {
                let t0 = Instant::now();
                let mut sv = StateVector::new(2, parallel);
                let t1 = Instant::now();
                let out = run_param_grad_loop(&mut sv, args.steps, args.theta);
                let t2 = Instant::now();
                std::hint::black_box(out);
                (
                    (t1 - t0).as_secs_f64() * 1000.0,
                    (t2 - t1).as_secs_f64() * 1000.0,
                )
            }
        }
    };

    for _ in 0..args.warmup {
        let _ = run_once();
    }

    let mut build_times = Vec::with_capacity(args.runs);
    let mut exec_times = Vec::with_capacity(args.runs);
    let mut total_times = Vec::with_capacity(args.runs);

    for _ in 0..args.runs {
        let (b, e) = run_once();
        build_times.push(b);
        exec_times.push(e);
        total_times.push(b + e);
    }

    let build_mean = mean(&build_times);
    let exec_mean = mean(&exec_times);
    let total_mean = mean(&total_times);
    let total_median = median(&total_times);
    let total_std = std_dev(&total_times);
    let sv_mem_mb = ((1usize << n_qubits) * std::mem::size_of::<num_complex::Complex64>()) as f64
        / (1024.0 * 1024.0);
    let peak_mem_mb = read_peak_rss_mb().max(sv_mem_mb);

    let row = format!(
        "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4}",
        algo_label,
        stack,
        n_qubits,
        args.runs,
        build_mean,
        exec_mean,
        total_mean,
        total_median,
        total_std,
        peak_mem_mb
    );

    if let Some(csv_path) = &args.out_csv {
        let write_header = !csv_path.exists()
            || fs::metadata(csv_path)
                .map(|m| m.len() == 0)
                .unwrap_or(true);
        if let Some(parent) = csv_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).expect("failed to create CSV parent directory");
            }
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(csv_path)
            .expect("failed to open output CSV");
        if write_header {
            writeln!(
                f,
                "algorithm,stack,num_qubits,runs,build_mean_ms,exec_mean_ms,total_mean_ms,total_median_ms,total_std_ms,peak_mem_mb"
            )
            .expect("failed to write CSV header");
        }
        writeln!(f, "{}", row).expect("failed to write CSV row");
    }

    println!("{}", row);
}
