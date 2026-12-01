"""
Publication Figure Regenerator (Figures 1–4)
=============================================

Auto-discovers the newest completed experiment JSON artifacts under ``results/``
and exports Springer LNCS-compliant Figures 1–4 (300 DPI PNG + vector PDF) to
``figures/``, without hardcoded ``Figure X:`` headers inside the images.

Usage:
    python figure.py
"""

import glob
import json
import os
import sys
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.analysis.visualization import (
    plot_fuzzy_improvements,
    plot_kp_scaling,
    plot_performance_comparison,
    plot_scenario_breakdown,
)
from src.scaling.scaling_laws import generate_variants


def find_latest_json(pattern: str, prefer_budget: Optional[str] = None) -> Optional[str]:
    """Return path to the newest valid JSON matching ``pattern`` by ISO timestamp."""
    candidates = glob.glob(pattern)
    if not candidates:
        return None

    loaded = []
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        ts = data.get("timestamp", "")
        budget = data.get("budget", "unknown")
        if ts:
            loaded.append((budget, ts, path))

    if not loaded:
        return None

    if prefer_budget is not None:
        preferred = [x for x in loaded if x[0] == prefer_budget]
        pool = preferred if preferred else loaded
    else:
        pool = loaded

    pool.sort(key=lambda x: x[1], reverse=True)
    return pool[0][2]


def main() -> None:
    os.makedirs("figures", exist_ok=True)

    # 1. Figures 1 & 2 from latest scaling_results.json
    scaling_path = find_latest_json("results/scaling_*/scaling_results.json", prefer_budget="full")
    if scaling_path:
        print(f"[figure] Scaling source: {scaling_path}")
        with open(scaling_path, "r", encoding="utf-8") as f:
            sdata = json.load(f)

        variants = generate_variants()
        factors_sorted = sorted(variants.keys())
        masses = [variants[f]["mass"] for f in factors_sorted]
        gains = sdata["optimal_gains"]

        kp_z = [gains[str(f)][0] for f in factors_sorted]
        kd_z = [gains[str(f)][2] for f in factors_sorted]
        kp_rp = [float(np.mean([gains[str(f)][3], gains[str(f)][6]])) for f in factors_sorted]
        kp_yaw = [gains[str(f)][9] for f in factors_sorted]

        plot_kp_scaling(
            masses,
            kp_z,
            kp_rp,
            kd_z,
            kp_yaw=kp_yaw,
            output_path="figures/fig1_kp_scaling.png",
            also_pdf=True,
        )
        print("[figure] Saved figures/fig1_kp_scaling.{png,pdf}")

        transfer = sorted(sdata["transfer"], key=lambda x: x["target_factor"])
        plot_performance_comparison(
            [f"{r['target_factor']}x" for r in transfer],
            [r["fit_unscaled"] for r in transfer],
            [r["fit_scaled"] for r in transfer],
            [r["fit_optimal"] for r in transfer],
            output_path="figures/fig2_performance.png",
            also_pdf=True,
        )
        print("[figure] Saved figures/fig2_performance.{png,pdf}")
    else:
        print("[figure] Skipping Figures 1 & 2 (no scaling_results.json found).")

    # 2. Figure 3 from latest comparison_results.json
    comp_path = find_latest_json("results/comparison_*/comparison_results.json")
    if comp_path:
        print(f"[figure] Comparison source: {comp_path}")
        with open(comp_path, "r", encoding="utf-8") as f:
            cdata = json.load(f)

        labels = [
            f"{code}: {name}"
            for code, name in zip(cdata["scenarios"], cdata["scenario_names"])
        ]
        plot_scenario_breakdown(
            labels,
            cdata["fit_unscaled"],
            cdata["fit_static"],
            cdata["fit_fuzzy"],
            cdata["fit_optimal"],
            output_path="figures/fig3_scenarios.png",
            also_pdf=True,
        )
        print("[figure] Saved figures/fig3_scenarios.{png,pdf}")
    else:
        print("[figure] Skipping Figure 3 (no comparison_results.json found).")

    # 3. Figure 4 from latest fuzzy_results.json
    fuzzy_path = find_latest_json("results/fuzzy_*/fuzzy_results.json")
    if fuzzy_path:
        print(f"[figure] Fuzzy source: {fuzzy_path}")
        with open(fuzzy_path, "r", encoding="utf-8") as f:
            fdata = json.load(f)

        if "per_scenario_mean_improvement" in fdata:
            names = list(fdata["per_scenario_mean_improvement"].keys())
            means = [fdata["per_scenario_mean_improvement"][n] for n in names]
        else:
            seen = []
            for r in fdata["results"]:
                if r["scenario"] not in seen:
                    seen.append(r["scenario"])
            names = seen
            means = [
                float(np.mean([r["improvement"] for r in fdata["results"] if r["scenario"] == n]))
                for n in names
            ]

        plot_fuzzy_improvements(
            names,
            means,
            output_path="figures/fig4_fuzzy_improvements.png",
            also_pdf=True,
        )
        print("[figure] Saved figures/fig4_fuzzy_improvements.{png,pdf}")
    else:
        print("[figure] Skipping Figure 4 (no fuzzy_results.json found).")


if __name__ == "__main__":
    main()
