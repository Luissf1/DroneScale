"""
Publication-Grade Visualization (Springer LNCS Compliant)
=========================================================

Generates Figures 1–4 at 300 DPI (PNG + optional vector PDF) with clean
typography, colorblind-safe palettes, and NO embedded ``Figure X:`` headers
(Springer LNCS handles numbered figure captions externally in LaTeX).

Author: Luis Adrian Silva Reyes
"""

import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np

from .metrics import fit_power_law


def _ensure_parent(output_path: str) -> None:
    """Create parent directory if output_path includes one."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _save_figure(fig: plt.Figure, output_path: str, also_pdf: bool = False) -> str:
    """Save figure at 300 DPI PNG (and optional vector PDF for LaTeX/LNCS)."""
    _ensure_parent(output_path)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    if also_pdf:
        root, _ = os.path.splitext(output_path)
        fig.savefig(f"{root}.pdf", bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------- #
# Figure 1: PID gain scaling with quadrotor mass
# ---------------------------------------------------------------------- #
def plot_kp_scaling(
    masses: List[float],
    kp_z: List[float],
    kp_attitude_avg: List[float],
    kd_z: List[float],
    output_path: str = "figures/fig1_kp_scaling.png",
    subtitle: str = "",
    kp_yaw: Optional[List[float]] = None,
    also_pdf: bool = False,
) -> str:
    """
    Generate Figure 1: empirical power-law scaling of PSO-optimized PID gains
    across all quadrotor platforms (0.5x, 1.0x, 2.0x, 5.0x) with theoretical
    dynamic-similarity reference curves.

    Note: Embedded 'Figure 1:' titles are omitted for Springer LNCS compliance.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    masses_arr = np.asarray(masses, dtype=float)
    kp_z_arr = np.asarray(kp_z, dtype=float)
    kp_att_arr = np.asarray(kp_attitude_avg, dtype=float)
    kd_z_arr = np.asarray(kd_z, dtype=float)
    m_fit = np.linspace(float(np.min(masses_arr)), float(np.max(masses_arr)), 150)

    # (a) Altitude Kp scaling (theory: m^1.00)
    fit_z = fit_power_law(masses_arr, kp_z_arr)
    axes[0].scatter(masses_arr, kp_z_arr, s=90, color="#1f77b4", edgecolor="black", zorder=5, label="PSO optimal")
    axes[0].plot(
        m_fit,
        fit_z["a"] * (m_fit ** fit_z["b"]),
        color="#d62728",
        linewidth=2.0,
        label=f"Fit: $K_{{pz}} \\propto m^{{{fit_z['b']:.2f}}}$ ($R^2={fit_z['r_squared']:.3f}$)",
    )
    # Theoretical reference anchored at 1.0x
    idx_1x = int(np.argmin(np.abs(masses_arr - 1.0)))
    axes[0].plot(
        m_fit,
        kp_z_arr[idx_1x] * (m_fit / masses_arr[idx_1x]) ** 1.0,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.6,
        label="Theory: $\\propto m^{1.00}$",
    )
    axes[0].set_xlabel("Platform Mass (kg)", fontsize=11)
    axes[0].set_ylabel("$K_{p,z}$ (Altitude)", fontsize=11)
    axes[0].set_title("(a) Altitude Proportional Gain", fontweight="bold", fontsize=11.5)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9, loc="upper left")

    # (b) Roll/Pitch (and optional Yaw) Kp scaling
    fit_att = fit_power_law(masses_arr, kp_att_arr)
    att_label = "Roll/Pitch avg" if kp_yaw is not None else "Attitude avg"
    axes[1].scatter(masses_arr, kp_att_arr, s=90, color="#ff7f0e", edgecolor="black", zorder=5, label=f"{att_label} (PSO)")
    axes[1].plot(
        m_fit,
        fit_att["a"] * (m_fit ** fit_att["b"]),
        color="#d62728",
        linewidth=2.0,
        label=f"Fit: $\\propto m^{{{fit_att['b']:.2f}}}$ ($R^2={fit_att['r_squared']:.3f}$)",
    )
    axes[1].plot(
        m_fit,
        kp_att_arr[idx_1x] * (m_fit / masses_arr[idx_1x]) ** (4.0 / 3.0),
        color="#2ca02c",
        linestyle="--",
        linewidth=1.6,
        label="Theory (Roll/Pitch): $\\propto m^{1.33}$",
    )
    if kp_yaw is not None:
        kp_yaw_arr = np.asarray(kp_yaw, dtype=float)
        fit_yaw = fit_power_law(masses_arr, kp_yaw_arr)
        axes[1].scatter(masses_arr, kp_yaw_arr, s=75, marker="^", color="#9467bd", edgecolor="black", zorder=5, label="Yaw (PSO)")
        axes[1].plot(
            m_fit,
            fit_yaw["a"] * (m_fit ** fit_yaw["b"]),
            color="#9467bd",
            linestyle="-.",
            linewidth=1.8,
            label=f"Yaw fit: $\\propto m^{{{fit_yaw['b']:.2f}}}$ ($R^2={fit_yaw['r_squared']:.3f}$)",
        )
    axes[1].set_xlabel("Platform Mass (kg)", fontsize=11)
    axes[1].set_ylabel("$K_p$ (Rotational Axes)", fontsize=11)
    axes[1].set_title("(b) Attitude & Yaw Proportional Gains", fontweight="bold", fontsize=11.5)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="upper left")

    # (c) Comparison of gain types (log-log clarity)
    axes[2].plot(masses_arr, kp_z_arr, "o-", markersize=7, color="#1f77b4", label="$K_{p,z}$ (altitude)")
    axes[2].plot(masses_arr, kd_z_arr, "s-", markersize=7, color="#2ca02c", label="$K_{d,z}$ (altitude)")
    axes[2].plot(masses_arr, kp_att_arr, "D-", markersize=7, color="#ff7f0e", label=f"$K_p$ ({att_label})")
    if kp_yaw is not None:
        axes[2].plot(masses_arr, np.asarray(kp_yaw, dtype=float), "^-", markersize=7, color="#9467bd", label="$K_{p,\\psi}$ (yaw)")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Platform Mass (kg, log scale)", fontsize=11)
    axes[2].set_ylabel("Optimal Gain Value (log scale)", fontsize=11)
    axes[2].set_title("(c) Log-Log Scaling Across Gain Types", fontweight="bold", fontsize=11.5)
    axes[2].grid(True, which="both", alpha=0.3)
    axes[2].legend(fontsize=9, loc="upper left")

    if subtitle:
        fig.suptitle(subtitle, fontsize=11, y=1.02)

    fig.tight_layout()
    return _save_figure(fig, output_path, also_pdf=also_pdf)


# ---------------------------------------------------------------------- #
# Figure 2: Transfer performance comparison
# ---------------------------------------------------------------------- #
def plot_performance_comparison(
    target_names: List[str],
    fit_unscaled: List[float],
    fit_scaled: List[float],
    fit_optimal: List[float],
    output_path: str = "figures/fig2_performance.png",
    also_pdf: bool = False,
) -> str:
    """
    Generate Figure 2: E1–E5 transfer fitness comparison (Unscaled vs. Scaled
    vs. Re-Optimized PSO) and relative improvement over unscaled transfer.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    x = np.arange(len(target_names))
    width = 0.25

    ax1.bar(
        x - width, fit_unscaled, width,
        label="Unscaled Transfer", color="#d62728", alpha=0.85, edgecolor="black",
    )
    ax1.bar(
        x, fit_scaled, width,
        label="Static Scaled Transfer", color="#2ca02c", alpha=0.85, edgecolor="black",
    )
    ax1.bar(
        x + width, fit_optimal, width,
        label="Target Re-Optimized PSO", color="#1f77b4", alpha=0.85, edgecolor="black",
    )

    ax1.set_xlabel("Target Quadrotor Size", fontsize=11)
    ax1.set_ylabel("Joint E1–E5 Fitness (lower is better)", fontsize=11)
    ax1.set_title("(a) Transfer Fitness Comparison", fontweight="bold", fontsize=11.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(target_names, fontsize=10.5)
    ax1.legend(fontsize=9.5)
    ax1.grid(True, alpha=0.3, axis="y")

    improvements = [
        (u - s) / u * 100.0 if u > 0 else 0.0
        for u, s in zip(fit_unscaled, fit_scaled)
    ]
    bars = ax2.bar(x, improvements, width=0.45, color="#2ca02c", alpha=0.85, edgecolor="black")
    ax2.set_xlabel("Target Quadrotor Size", fontsize=11)
    ax2.set_ylabel("Fitness Reduction vs. Unscaled (%)", fontsize=11)
    ax2.set_title("(b) Relative Improvement from Scaling", fontweight="bold", fontsize=11.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(target_names, fontsize=10.5)
    ax2.set_ylim(0, max(improvements + [10.0]) * 1.15)
    ax2.grid(True, alpha=0.3, axis="y")
    for bar, imp in zip(bars, improvements):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            imp + 1.2,
            f"{imp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    return _save_figure(fig, output_path, also_pdf=also_pdf)


# ---------------------------------------------------------------------- #
# Figure 3: Per-scenario four-way comparison on 5.0x platform
# ---------------------------------------------------------------------- #
def plot_scenario_breakdown(
    scenario_names: List[str],
    fit_unscaled: List[float],
    fit_scaled: List[float],
    fit_fuzzy: List[float],
    fit_optimal: List[float],
    output_path: str = "figures/fig3_scenarios.png",
    also_pdf: bool = False,
) -> str:
    """
    Generate Figure 3: per-scenario (E1–E5) four-way controller comparison on
    the 5.0x quadrotor under operational disturbances.
    """
    fig, ax = plt.subplots(figsize=(12, 5.2))
    x = np.arange(len(scenario_names))
    width = 0.2

    ax.bar(
        x - 1.5 * width, fit_unscaled, width,
        label="Unscaled Transfer", color="#d62728", alpha=0.85, edgecolor="black",
    )
    ax.bar(
        x - 0.5 * width, fit_scaled, width,
        label="Static Scaled", color="#2ca02c", alpha=0.85, edgecolor="black",
    )
    ax.bar(
        x + 0.5 * width, fit_fuzzy, width,
        label="Fuzzy Adaptive (Mamdani)", color="#9467bd", alpha=0.85, edgecolor="black",
    )
    ax.bar(
        x + 1.5 * width, fit_optimal, width,
        label="Target Re-Optimized PSO", color="#1f77b4", alpha=0.85, edgecolor="black",
    )

    ax.set_xlabel("Flight Scenario", fontsize=11)
    ax.set_ylabel("Closed-Loop Fitness (lower is better)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, rotation=15, ha="right", fontsize=10)
    ax.legend(fontsize=9.5, ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    return _save_figure(fig, output_path, also_pdf=also_pdf)


# ---------------------------------------------------------------------- #
# Figure 4: Fuzzy adaptive 3-platform mean improvement per disturbance
# ---------------------------------------------------------------------- #
def plot_fuzzy_improvements(
    scenario_names: List[str],
    improvements: List[float],
    output_path: str = "figures/fig4_fuzzy_improvements.png",
    also_pdf: bool = False,
) -> str:
    """
    Generate Figure 4: 3-platform arithmetic mean improvement (%) of real-time
    Mamdani fuzzy adaptation over static scaling across disturbance scenarios
    D0–D7.
    """
    fig, ax = plt.subplots(figsize=(11, 5.0))
    x = np.arange(len(scenario_names))
    colors = ["#2ca02c" if imp >= 0 else "#d62728" for imp in improvements]

    bars = ax.bar(x, improvements, color=colors, alpha=0.85, edgecolor="black")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Disturbance Scenario (Evaluated on E1 Reference)", fontsize=11)
    ax.set_ylabel("3-Platform Mean Improvement over Static Scaling (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_names, rotation=20, ha="right", fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    ymin = min(improvements + [0.0])
    ymax = max(improvements + [5.0])
    pad_top = max(3.0, 0.14 * (ymax - ymin))
    pad_bot = max(2.0, 0.12 * (ymax - ymin)) if ymin < 0 else 1.5
    ax.set_ylim(ymin - pad_bot, ymax + pad_top)

    for bar, imp in zip(bars, improvements):
        va = "bottom" if imp >= 0 else "top"
        offset = 0.6 if imp >= 0 else -0.6
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            imp + offset,
            f"{imp:+.1f}%",
            ha="center",
            va=va,
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    return _save_figure(fig, output_path, also_pdf=also_pdf)
