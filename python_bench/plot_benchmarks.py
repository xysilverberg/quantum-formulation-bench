"""Curve-only publication plots following the DiracTE / PaperB_plots.ipynb style.

All bar charts and rectangular callout boxes are removed in favor of clean
solid/dashed curve plots, crisp box frames, minor locators, and plain text
annotations matching standard APS / REVTeX 4.2 journal aesthetics.

Supports `--lang en` (default) and `--lang id` plus custom `--fig-dir`.

Reads `results/benchmark_results.csv` and produces:
  - `fig1_scaling_log.{png,pdf}`
  - `fig2_overhead_curves.{png,pdf}`
  - `fig3_speedup_ratio.{png,pdf}`
  - `fig4_param_grad_comparison.{png,pdf}`
  - `results/summary_table.md` (when using default `--fig-dir`)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
import numpy as np
import pandas as pd

SMALL_SIZE = 12
MEDIUM_SIZE = 14
BIGGER_SIZE = 16

plt.rc("font", size=SMALL_SIZE)
plt.rc("legend", fontsize=SMALL_SIZE)
plt.rc("xtick", labelsize=MEDIUM_SIZE)
plt.rc("ytick", labelsize=MEDIUM_SIZE)
plt.rc("axes", labelsize=BIGGER_SIZE)
plt.rc("axes", titlesize=BIGGER_SIZE)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"
DEFAULT_FIG_DIR = PROJECT_ROOT / "results" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "results" / "summary_table.md"

FIG_DIR = DEFAULT_FIG_DIR

STACK_STYLE = {
    "rust_seq":            {"label": "Rust (Seq)",                  "color": "royalblue", "marker": "o", "ls": "-"},
    "rust_par":            {"label": "Rust (Rayon Par)",            "color": "darkgreen", "marker": "s", "ls": "--"},
    "qiskit_statevector":  {"label": "Qiskit (Statevector)",        "color": "crimson",   "marker": "^", "ls": "-"},
    "qiskit_aer":          {"label": "Qiskit (Aer C++)",            "color": "maroon",    "marker": "D", "ls": "-."},
    "pennylane_default":   {"label": "PennyLane (default.qubit)",   "color": "purple",    "marker": "v", "ls": "-"},
    "pennylane_lightning": {"label": "PennyLane (lightning.qubit)", "color": "teal",      "marker": "P", "ls": ":"},
}

STACK_ORDER = [
    "rust_seq",
    "rust_par",
    "qiskit_statevector",
    "qiskit_aer",
    "pennylane_default",
    "pennylane_lightning",
]

TEXTS = {
    "en": {
        "qft_title": "QFT",
        "grover_title": "Grover's Search",
        "xlabel_qubits": r"Number of qubits $n$",
        "ylabel_total_time": r"Total time (ms)",
        "ylabel_time": r"Time (ms)",
        "exec_solid": "Execution (solid)",
        "build_dashed": "Build / Setup (dashed)",
        "parity": r"Parity ($1\times$)",
        "var_title": r"Total Variational Time ($n = 2$)",
        "latency_title": r"Mean Latency per Step",
        "xlabel_steps": r"Optimization steps",
        "ylabel_ms_per_step": r"Time per step (ms/step)",
    },
    "id": {
        "qft_title": "QFT",
        "grover_title": "Pencarian Grover",
        "xlabel_qubits": r"Jumlah qubit $n$",
        "ylabel_total_time": r"Waktu total (ms)",
        "ylabel_time": r"Waktu (ms)",
        "exec_solid": "Eksekusi (garis penuh)",
        "build_dashed": "Build / Setup (putus-putus)",
        "parity": r"Paritas ($1\times$)",
        "var_title": r"Total Waktu Variasional ($n = 2$)",
        "latency_title": r"Latensi Rata-rata per Langkah",
        "xlabel_steps": r"Langkah optimasi",
        "ylabel_ms_per_step": r"Waktu per langkah (ms/langkah)",
    },
}

PAR_MIN_QUBITS = 10

def save_figure(fig: plt.Figure, name: str, pdf_only: bool = False) -> None:
    """Export vector PDF (and 300 DPI PNG unless `pdf_only=True`) to `FIG_DIR`."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{name}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    if pdf_only:
        plt.close(fig)
        print(f"Saved: {name}.pdf to {FIG_DIR}")
    else:
        png_path = FIG_DIR / f"{name}.png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {name}.pdf and {name}.png to {FIG_DIR}")

def _apply_log_minor_ticks(ax: plt.Axes, axis: str = "y") -> None:
    """Apply crisp logarithmic minor ticks matching DiracTE minor-locator styling."""
    if axis in ("y", "both"):
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
    if axis in ("x", "both"):
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.xaxis.set_minor_formatter(NullFormatter())

def _panel_tag(ax: plt.Axes, tag: str, x: float = 0.04, y: float = 0.94) -> None:
    """Place plain bold panel label `(a)`, `(b)`, ... without a surrounding box."""
    ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        fontsize=BIGGER_SIZE,
        fontweight="bold",
        va="top",
        ha="left",
    )

def _find_crossover(sub: pd.DataFrame) -> tuple[int, float] | None:
    """Find smallest n >= PAR_MIN_QUBITS where rust_par becomes faster than rust_seq."""
    seq = sub[sub["stack"] == "rust_seq"].set_index("num_qubits")["total_mean_ms"]
    par = sub[sub["stack"] == "rust_par"].set_index("num_qubits")["total_mean_ms"]
    common = sorted(n for n in (set(seq.index) & set(par.index)) if n >= PAR_MIN_QUBITS)
    prev_par_slower = False
    for n in common:
        if par[n] >= seq[n]:
            prev_par_slower = True
        elif prev_par_slower and par[n] < seq[n]:
            return int(n), float(par[n])
    return None

def plot_fig1_scaling(df: pd.DataFrame, t: dict[str, str], pdf_only: bool = False) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.subplots_adjust(wspace=0.25, top=0.79)

    configs = [
        (axs[0], "qft", "(a)", t["qft_title"]),
        (axs[1], "grover", "(b)", t["grover_title"]),
    ]

    for ax, algo, tag, title in configs:
        sub = df[df["algorithm"] == algo]
        for stack in STACK_ORDER:
            s = sub[sub["stack"] == stack].sort_values("num_qubits")
            if s.empty:
                continue
            st = STACK_STYLE[stack]
            y = s["total_mean_ms"].to_numpy()
            yerr = s["total_std_ms"].to_numpy()
            yerr_lo = np.minimum(yerr, y * 0.6)
            ax.errorbar(
                s["num_qubits"],
                y,
                yerr=[yerr_lo, yerr],
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.9,
                markersize=5.5,
                markeredgecolor="white",
                markeredgewidth=0.4,
                capsize=2.5,
                elinewidth=1.2,
            )

        ax.set_yscale("log")
        ax.set_title(title, pad=8)
        ax.set_xlabel(t["xlabel_qubits"])
        ax.set_ylabel(t["ylabel_total_time"])
        ax.set_xticks(sorted(sub["num_qubits"].unique()))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        _apply_log_minor_ticks(ax, "y")
        ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
        ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True)

        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin * 0.45, ymax * 4.5)
        _panel_tag(ax, tag)

        crossover = _find_crossover(sub)
        if crossover is not None:
            cx, cy = crossover
            ax.annotate(
                rf"Par $<$ Seq ($n={cx}$)",
                xy=(cx, cy),
                xytext=(cx - 3.8, cy * 0.0010),
                fontsize=SMALL_SIZE,
                color="darkgreen",
                fontweight="bold",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="->", lw=1.3, color="black", shrinkA=2, shrinkB=5),
            )

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=3,
        frameon=False,
        fontsize=SMALL_SIZE,
        columnspacing=1.3,
        handletextpad=0.5,
    )

    save_figure(fig, "fig1_scaling_log", pdf_only=pdf_only)

def plot_fig2_overhead_curves(df: pd.DataFrame, t: dict[str, str], pdf_only: bool = False) -> None:
    """Pure curve-only decomposition: execution time (solid) vs. build/setup time (dashed)."""
    curve_stacks = [
        "rust_seq",
        "qiskit_statevector",
        "qiskit_aer",
        "pennylane_default",
        "pennylane_lightning",
    ]
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.subplots_adjust(wspace=0.25, top=0.77)

    configs = [
        (axs[0], "qft", "(a)", t["qft_title"]),
        (axs[1], "grover", "(b)", t["grover_title"]),
    ]

    for ax, algo, tag, title in configs:
        sub = df[df["algorithm"] == algo]
        for stack in curve_stacks:
            s = sub[sub["stack"] == stack].sort_values("num_qubits")
            if s.empty:
                continue
            st = STACK_STYLE[stack]
            ax.plot(
                s["num_qubits"],
                s["exec_mean_ms"],
                color=st["color"],
                linestyle="-",
                marker=st["marker"],
                linewidth=1.9,
                markersize=5.0,
                markeredgecolor="white",
                markeredgewidth=0.35,
            )
            ax.plot(
                s["num_qubits"],
                s["build_mean_ms"],
                color=st["color"],
                linestyle="--",
                linewidth=1.45,
                alpha=0.88,
            )

        ax.set_yscale("log")
        ax.set_title(title, pad=8)
        ax.set_xlabel(t["xlabel_qubits"])
        ax.set_ylabel(t["ylabel_time"])
        ax.set_xticks(sorted(sub["num_qubits"].unique()))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        _apply_log_minor_ticks(ax, "y")
        ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
        ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(max(ymin * 0.45, 1e-5), ymax * 4.5)
        _panel_tag(ax, tag)

    stack_handles = [
        plt.Line2D(
            [0], [0],
            color=STACK_STYLE[s]["color"],
            marker=STACK_STYLE[s]["marker"],
            linestyle="-",
            linewidth=1.9,
            markersize=5.5,
            label=STACK_STYLE[s]["label"],
        )
        for s in curve_stacks
    ]
    style_handles = [
        plt.Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label=t["exec_solid"]),
        plt.Line2D([0], [0], color="black", linestyle="--", linewidth=1.5, label=t["build_dashed"]),
    ]
    fig.legend(
        handles=stack_handles + style_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=4,
        frameon=False,
        fontsize=SMALL_SIZE - 0.5,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    save_figure(fig, "fig2_overhead_curves", pdf_only=pdf_only)

def plot_fig3_speedup(df: pd.DataFrame, t: dict[str, str], pdf_only: bool = False) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 5.1))
    fig.subplots_adjust(wspace=0.25, top=0.81)

    configs = [
        (axs[0], "qft", "(a)", t["qft_title"]),
        (axs[1], "grover", "(b)", t["grover_title"]),
    ]

    for ax, algo, tag, title in configs:
        sub = df[df["algorithm"] == algo]
        rust_sub = sub[sub["stack"].isin(["rust_seq", "rust_par"])]
        rust_best = rust_sub.groupby("num_qubits")["total_mean_ms"].min()

        for stack in ["qiskit_statevector", "qiskit_aer", "pennylane_default", "pennylane_lightning"]:
            s = sub[sub["stack"] == stack].sort_values("num_qubits")
            if s.empty:
                continue
            common_n = [int(n) for n in s["num_qubits"] if n in rust_best.index]
            if not common_n:
                continue
            s_idx = s.set_index("num_qubits").loc[common_n]
            ratio = s_idx["total_mean_ms"].to_numpy() / rust_best.loc[common_n].to_numpy()
            st = STACK_STYLE[stack]
            ax.plot(
                common_n,
                ratio,
                label=f"{st['label']} / Rust",
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.9,
                markersize=5.8,
                markeredgecolor="white",
                markeredgewidth=0.4,
            )

        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.1, label=t["parity"])
        ax.set_yscale("log")
        ax.set_title(title, pad=8)
        ax.set_xlabel(t["xlabel_qubits"])
        ax.set_ylabel(r"$t_{\mathrm{stack}} / t_{\mathrm{Rust}}$")
        ax.set_xticks(sorted(sub["num_qubits"].unique()))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        _apply_log_minor_ticks(ax, "y")
        ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
        ax.tick_params(axis="both", which="minor", direction="in", top=True, right=True)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin * 0.65, ymax * 6.5)
        _panel_tag(ax, tag)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=3,
        frameon=False,
        fontsize=SMALL_SIZE - 0.5,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    save_figure(fig, "fig3_speedup_ratio", pdf_only=pdf_only)

def plot_fig4_param_grad(df: pd.DataFrame, t: dict[str, str], pdf_only: bool = False) -> None:
    """Curve-only variational loop analysis: total time and latency per optimization step."""
    p = df[df["algorithm"].str.startswith("param_grad_")].copy()
    p["steps"] = p["algorithm"].str.replace("param_grad_", "", regex=False).astype(int)
    p["ms_per_step"] = p["total_mean_ms"] / p["steps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1))
    fig.subplots_adjust(wspace=0.27, top=0.79)
    stacks = [s for s in STACK_ORDER if s in set(p["stack"])]

    for stack in stacks:
        s = p[p["stack"] == stack].sort_values("steps")
        st = STACK_STYLE[stack]
        ax1.plot(
            s["steps"],
            s["total_mean_ms"],
            label=st["label"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=1.9,
            markersize=6.0,
            markeredgecolor="white",
            markeredgewidth=0.4,
        )
        ax2.plot(
            s["steps"],
            s["ms_per_step"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["ls"],
            linewidth=1.9,
            markersize=6.0,
            markeredgecolor="white",
            markeredgewidth=0.4,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_title(t["var_title"], pad=8)
    ax1.set_xlabel(t["xlabel_steps"])
    ax1.set_ylabel(t["ylabel_total_time"])
    _apply_log_minor_ticks(ax1, "both")
    ax1.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax1.tick_params(axis="both", which="minor", direction="in", top=True, right=True)
    ymin1, ymax1 = ax1.get_ylim()
    ax1.set_ylim(ymin1 * 0.4, ymax1 * 4.5)
    _panel_tag(ax1, "(a)")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title(t["latency_title"], pad=8)
    ax2.set_xlabel(t["xlabel_steps"])
    ax2.set_ylabel(t["ylabel_ms_per_step"])
    _apply_log_minor_ticks(ax2, "both")
    ax2.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax2.tick_params(axis="both", which="minor", direction="in", top=True, right=True)
    ymin2, ymax2 = ax2.get_ylim()
    ax2.set_ylim(ymin2 * 0.4, ymax2 * 4.5)
    _panel_tag(ax2, "(b)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.99),
        ncol=3,
        frameon=False,
        fontsize=SMALL_SIZE,
        columnspacing=1.3,
        handletextpad=0.5,
    )

    save_figure(fig, "fig4_param_grad_comparison", pdf_only=pdf_only)

def generate_summary_table(df: pd.DataFrame) -> None:
    def _val(algo: str, stack: str, n: int | None = None) -> float | None:
        sub = df[(df["algorithm"] == algo) & (df["stack"] == stack)]
        if n is not None:
            sub = sub[sub["num_qubits"] == n]
        if sub.empty:
            return None
        return float(sub["total_mean_ms"].iloc[0])

    def _fmt(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.4f} ms" if v < 1.0 else f"{v:.2f} ms"

    qft_co = _find_crossover(df[df["algorithm"] == "qft"])
    grv_co = _find_crossover(df[df["algorithm"] == "grover"])

    bell_rs = _val("bell", "rust_seq", 2)
    bell_qk = _val("bell", "qiskit_statevector", 2)
    bell_aer = _val("bell", "qiskit_aer", 2)
    bell_pl = _val("bell", "pennylane_default", 2)
    bell_ltg = _val("bell", "pennylane_lightning", 2)

    qft16_rs = _val("qft", "rust_seq", 16)
    qft16_rp = _val("qft", "rust_par", 16)
    qft16_qk = _val("qft", "qiskit_statevector", 16)
    qft16_aer = _val("qft", "qiskit_aer", 16)
    qft16_pl = _val("qft", "pennylane_default", 16)
    qft16_ltg = _val("qft", "pennylane_lightning", 16)

    qft20_rs = _val("qft", "rust_seq", 20)
    qft20_rp = _val("qft", "rust_par", 20)
    qft20_aer = _val("qft", "qiskit_aer", 20)
    qft20_ltg = _val("qft", "pennylane_lightning", 20)

    grv12_rs = _val("grover", "rust_seq", 12)
    grv12_rp = _val("grover", "rust_par", 12)
    grv12_qk = _val("grover", "qiskit_statevector", 12)
    grv12_aer = _val("grover", "qiskit_aer", 12)
    grv12_pl = _val("grover", "pennylane_default", 12)
    grv12_ltg = _val("grover", "pennylane_lightning", 12)

    pg1000_rs = _val("param_grad_1000", "rust_seq", 2)
    pg1000_qk = _val("param_grad_1000", "qiskit_statevector", 2)
    pg1000_aer = _val("param_grad_1000", "qiskit_aer", 2)
    pg1000_pl = _val("param_grad_1000", "pennylane_default", 2)
    pg1000_ltg = _val("param_grad_1000", "pennylane_lightning", 2)

    speedup_qft16_aer = (
        f"{qft16_aer / min(qft16_rs, qft16_rp):.2f}x"
        if all(v is not None for v in (qft16_aer, qft16_rs, qft16_rp))
        else "N/A"
    )
    speedup_qft16_pl = (
        f"{qft16_pl / min(qft16_rs, qft16_rp):.2f}x"
        if all(v is not None for v in (qft16_pl, qft16_rs, qft16_rp))
        else "N/A"
    )

    lines = [
        "# Benchmark Summary & Stack Selection Guide",
        "",
        "Generated automatically from `results/benchmark_results.csv`.",
        "",
        "## 1. Key Measured Timings",
        "",
        "| Scenario | Rust (Seq) | Rust (Par) | Qiskit (SV) | Qiskit (Aer) | PennyLane (default) | PennyLane (lightning) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Bell ($n=2$) | {_fmt(bell_rs)} | {_fmt(_val('bell', 'rust_par', 2))} | {_fmt(bell_qk)} | {_fmt(bell_aer)} | {_fmt(bell_pl)} | {_fmt(bell_ltg)} |",
        f"| QFT ($n=16$) | {_fmt(qft16_rs)} | {_fmt(qft16_rp)} | {_fmt(qft16_qk)} | {_fmt(qft16_aer)} | {_fmt(qft16_pl)} | {_fmt(qft16_ltg)} |",
        f"| QFT ($n=20$) | {_fmt(qft20_rs)} | {_fmt(qft20_rp)} | {_fmt(_val('qft', 'qiskit_statevector', 20))} | {_fmt(qft20_aer)} | {_fmt(_val('qft', 'pennylane_default', 20))} | {_fmt(qft20_ltg)} |",
        f"| Grover ($n=12$) | {_fmt(grv12_rs)} | {_fmt(grv12_rp)} | {_fmt(grv12_qk)} | {_fmt(grv12_aer)} | {_fmt(grv12_pl)} | {_fmt(grv12_ltg)} |",
        f"| Variational (1000 steps) | {_fmt(pg1000_rs)} | N/A | {_fmt(pg1000_qk)} | {_fmt(pg1000_aer)} | {_fmt(pg1000_pl)} | {_fmt(pg1000_ltg)} |",
        "",
        "## 2. Parallelism Crossover & Speedup Ratios",
        "",
        f"- **QFT `Rust (Par) < Rust (Seq)` crossover ($n \\ge {PAR_MIN_QUBITS}$):** "
        + (f"`n = {qft_co[0]}` ({qft_co[1]:.2f} ms)" if qft_co else "not reached in tested range"),
        f"- **Grover `Rust (Par) < Rust (Seq)` crossover ($n \\ge {PAR_MIN_QUBITS}$):** "
        + (f"`n = {grv_co[0]}` ({grv_co[1]:.2f} ms)" if grv_co else "not reached in tested range"),
        f"- **Best Rust speedup vs. Qiskit Aer on QFT $n=16$:** {speedup_qft16_aer}",
        f"- **Best Rust speedup vs. PennyLane `default.qubit` on QFT $n=16$:** {speedup_qft16_pl}",
        "",
        "## 3. Practical Stack Selection Matrix",
        "",
        "| Workload / Regime | Recommended Stack | Data-Driven Rationale |",
        "|---|---|---|",
        f"| **Fast small loops** ($n \\le 8$, Bell) | **Pure Rust (`rust_seq`)** | Zero Python dispatch overhead; Bell completes in {_fmt(bell_rs)} vs {_fmt(bell_qk)} (Qiskit SV) and {_fmt(bell_pl)} (PennyLane). |",
        f"| **Heavy CPU kernels** ($14 \\le n \\le 20$) | **Pure Rust (`rust_seq` / `rust_par`)** | In-place bitwise updates with minimal footprint; QFT $n=20$ completes in {_fmt(min([v for v in [qft20_rs, qft20_rp] if v is not None], default=None))}. |",
        "| **Transpilation & quantum hardware** | **Qiskit (`Aer` / IBM Cloud)** | Mature compiler passes and direct hardware ecosystem. |",
        f"| **Rapid QML / VQE prototyping** | **PennyLane (`default` / `lightning`)** | Effortless declarative `qml.grad` automatic differentiation (1000 steps in {_fmt(pg1000_ltg if pg1000_ltg is not None else pg1000_pl)}). |",
        "| **Large VRAM regime** ($22 \\le n \\le 26$) | **GPU backends** | `cudarc` / `qiskit-aer-gpu` / `lightning.gpu` once statevectors outgrow CPU cache. |",
    ]
    text = "\n".join(lines) + "\n"
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(text, encoding="utf-8")
    print("\n" + text)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate DiracTE/APS curve-only benchmark plots.")
    parser.add_argument(
        "--lang",
        choices=("en", "id"),
        default="en",
        help="Language for figure titles, axis labels, and legends (default: en).",
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help="Output directory for figures (default: results/figures).",
    )
    parser.add_argument(
        "--pdf-only",
        action="store_true",
        help="Export only vector PDF files (ideal for lean Overleaf figure folders).",
    )
    return parser.parse_args()

def main() -> None:
    global FIG_DIR
    args = parse_args()
    FIG_DIR = args.fig_dir.resolve()
    t = TEXTS[args.lang]

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"{CSV_PATH} not found. Run run_all_benchmarks.py first.")
    df = pd.read_csv(CSV_PATH)
    plot_fig1_scaling(df, t, pdf_only=args.pdf_only)
    plot_fig2_overhead_curves(df, t, pdf_only=args.pdf_only)
    plot_fig3_speedup(df, t, pdf_only=args.pdf_only)
    plot_fig4_param_grad(df, t, pdf_only=args.pdf_only)

    if FIG_DIR == DEFAULT_FIG_DIR.resolve():
        generate_summary_table(df)

if __name__ == "__main__":
    main()
