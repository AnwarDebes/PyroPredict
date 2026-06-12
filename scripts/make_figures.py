"""Generate every figure used in the PyroPredict paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
FIGS_DIR = ROOT / "paper" / "figures"
FIGS_DIR.mkdir(parents=True, exist_ok=True)


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def load(name):
    return json.loads((RESULTS_DIR / name).read_text())


def fig_landscape_and_spread():
    """Two-panel: landscape (fuel + roads + population) + 4-hour CA spread."""
    from pyropredict import (
        synthesize_california_chaparral, generate_santa_ana,
        CellularAutomatonSpread, FUEL_MODELS, IGNITED, BURNT, UNBURNABLE,
    )
    land = synthesize_california_chaparral(seed=0)
    H, W = land.shape()
    # Fuel as integer index
    code_to_idx = {k: i for i, k in enumerate(FUEL_MODELS.keys())}
    fuel_int = np.array([[code_to_idx[str(land.fuel_code[r, c])]
                          for c in range(W)] for r in range(H)])
    colors = [FUEL_MODELS[k].color for k in FUEL_MODELS]
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    ax = axes[0]
    ax.imshow(fuel_int, cmap=cmap, vmin=0, vmax=len(FUEL_MODELS) - 1, origin="upper")
    # Population overlay
    pop = land.population
    nz = np.argwhere(pop > 0)
    if nz.size:
        ax.scatter(nz[:, 1], nz[:, 0], s=pop[pop > 0] / 4, c="black", alpha=0.4,
                   marker=".", label="Population")
    ax.set_title("Landscape: fuel + roads + population")
    ax.set_xlabel("col"); ax.set_ylabel("row")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FUEL_MODELS[k].color,
                              label=FUEL_MODELS[k].name) for k in FUEL_MODELS]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.35),
              fontsize=6, ncol=3)

    # 4-hour spread under Santa Ana
    w = generate_santa_ana(n_hours=6, mean_wind_kmh=80, wind_dir_deg=45, seed=0)
    ca = CellularAutomatonSpread(land)
    # Choose a clearly burnable ignition cell
    for ign_target in [(5, 40), (5, 30), (10, 35)]:
        if land.can_burn(*ign_target):
            ign = ign_target
            break
    res = ca.simulate([ign], w, n_hours=4, dt_min=15, seed=0)
    ax = axes[1]
    # Show landscape faded + spread overlaid
    ax.imshow(fuel_int, cmap=cmap, vmin=0, vmax=len(FUEL_MODELS) - 1,
              origin="upper", alpha=0.35)
    burning = (res.state == IGNITED) | (res.state == BURNT)
    fire_overlay = np.zeros((H, W, 4))
    fire_overlay[..., 0] = 1.0; fire_overlay[..., 3] = burning * 0.85
    ax.imshow(fire_overlay, origin="upper")
    ax.scatter([ign[1]], [ign[0]], s=80, marker="x", color="black",
                linewidth=2, label="Ignition")
    ax.set_title("4-hour Santa Ana spread (red = burned)")
    ax.set_xlabel("col"); ax.set_ylabel("row")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "landscape_and_spread.png", dpi=200)
    fig.savefig(FIGS_DIR / "landscape_and_spread.pdf")
    plt.close(fig)


def fig_forecast_accuracy():
    data = load("spread_accuracy.json")
    s = data["summary"]
    scenarios = [
        "Mediterranean_light_spotting",
        "Mediterranean_moderate_spotting",
        "Mediterranean_heavy_spotting",
    ]
    nice = {s: s.replace("Mediterranean_", "").replace("_", " ")
            for s in scenarios}
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    width = 0.35
    x = np.arange(len(scenarios))
    ca_iou = [s_data[f"{sc}/ca"]["iou_mean"] for sc in scenarios for s_data in [s]]
    hy_iou = [s_data[f"{sc}/hybrid"]["iou_mean"] for sc in scenarios for s_data in [s]]
    ca_iou = [s[f"{sc}/ca"]["iou_mean"] for sc in scenarios]
    hy_iou = [s[f"{sc}/hybrid"]["iou_mean"] for sc in scenarios]
    ax.bar(x - width / 2, ca_iou, width=width, color="#cf6679", label="CA only")
    ax.bar(x + width / 2, hy_iou, width=width, color="#3a7caf", label="Hybrid CA+ridge")
    ax.set_xticks(x); ax.set_xticklabels([nice[sc] for sc in scenarios])
    ax.set_ylabel("Burned-area IoU vs ground truth")
    ax.set_ylim(0, 1.0)
    ax.set_title("Spread-forecast accuracy: spotting drives the CA gap")
    ax.legend(loc="lower left")
    for i, v in enumerate(ca_iou):
        ax.text(i - width / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    for i, v in enumerate(hy_iou):
        ax.text(i + width / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "forecast_accuracy.png", dpi=200)
    fig.savefig(FIGS_DIR / "forecast_accuracy.pdf")
    plt.close(fig)


def fig_evacuation():
    data = load("evacuation.json")
    s = data["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    winds = sorted(set(int(k.split("_")[1]) for k in s.keys()))
    naive_trap = [s[f"wind_{w}_kmh"]["naive_trapped_fraction_mean"] * 100 for w in winds]
    aware_trap = [s[f"wind_{w}_kmh"]["aware_trapped_fraction_mean"] * 100 for w in winds]
    lives_saved = [s[f"wind_{w}_kmh"]["lives_saved_mean"] for w in winds]
    lives_std   = [s[f"wind_{w}_kmh"]["lives_saved_std"]  for w in winds]

    ax = axes[0]
    width = 0.35
    x = np.arange(len(winds))
    ax.bar(x - width / 2, naive_trap, width=width, color="#cf6679",
           label="Fire-naive routing")
    ax.bar(x + width / 2, aware_trap, width=width, color="#3a7caf",
           label="Forecast-aware routing")
    ax.set_xticks(x); ax.set_xticklabels([f"{w} km/h" for w in winds])
    ax.set_ylabel("Residents trapped by fire (%)")
    ax.set_title("Naive routing traps ~27%; aware routing 0%")
    ax.legend()
    for i, v in enumerate(naive_trap):
        ax.text(i - width / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    for i, v in enumerate(aware_trap):
        ax.text(i + width / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9)

    ax = axes[1]
    ax.bar(x, lives_saved, yerr=lives_std, capsize=4, color="#7caf3a")
    ax.set_xticks(x); ax.set_xticklabels([f"{w} km/h" for w in winds])
    ax.set_ylabel("Lives saved (forecast-aware vs naive)")
    ax.set_title("Per-scenario lives saved (3-seed mean)")
    for i, v in enumerate(lives_saved):
        ax.text(i, v + 80, f"+{v:.0f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "evacuation.png", dpi=200)
    fig.savefig(FIGS_DIR / "evacuation.pdf")
    plt.close(fig)


def fig_resources():
    data = load("resources.json")
    s = data["summary"]
    K_list = [1, 3, 5, 10]
    wind = 80.0
    rand_means = [s[f"wind_{wind}/K={K}/random"]["mean"] for K in K_list]
    rand_stds  = [s[f"wind_{wind}/K={K}/random"]["std"]  for K in K_list]
    blind_means = [s[f"wind_{wind}/K={K}/pop_greedy"]["mean"] for K in K_list]
    blind_stds  = [s[f"wind_{wind}/K={K}/pop_greedy"]["std"]  for K in K_list]
    aware_means = [s[f"wind_{wind}/K={K}/aware_greedy"]["mean"] for K in K_list]
    aware_stds  = [s[f"wind_{wind}/K={K}/aware_greedy"]["std"]  for K in K_list]

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.errorbar(K_list, rand_means, yerr=rand_stds, marker="o", color="#cf6679",
                label="Random placement", capsize=3)
    ax.errorbar(K_list, blind_means, yerr=blind_stds, marker="s", color="#cf914e",
                label="Forecast-blind (population-greedy)", capsize=3)
    ax.errorbar(K_list, aware_means, yerr=aware_stds, marker="D", color="#3a7caf",
                label="Forecast-aware greedy", capsize=3)
    ax.set_xlabel("Number of fire crews K")
    ax.set_ylabel("Residents saved")
    ax.set_xticks(K_list)
    ax.set_title(f"Crew placement: forecast-aware saves more than blind at all K (wind {wind} km/h)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "resources.png", dpi=200)
    fig.savefig(FIGS_DIR / "resources.pdf")
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.axis("off")
    boxes = [
        ("Weather forecast\n(wind, RH, T)",   0.02, 0.78, 0.20, 0.14, "#cfe6f7"),
        ("Landscape (fuel,\nterrain, roads)", 0.02, 0.55, 0.20, 0.14, "#fde2e1"),
        ("Population grid\n+ demographics",   0.02, 0.32, 0.20, 0.14, "#fff5cc"),
        ("Cellular automaton\n(Rothermel ROS)", 0.30, 0.78, 0.20, 0.14, "#dbf3d9"),
        ("Ridge residual\nlearner", 0.30, 0.55, 0.20, 0.14, "#dbf3d9"),
        ("Spread forecast\n(per-cell ignition time)", 0.55, 0.66, 0.22, 0.18, "#e7d3ff"),
        ("Forecast-aware\nevacuation router", 0.55, 0.36, 0.22, 0.14, "#cfe6f7"),
        ("Crew deployment\noptimiser", 0.80, 0.50, 0.16, 0.18, "#fde2e1"),
    ]
    for txt, x, y, w, h, c in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=c, edgecolor="black",
                                   linewidth=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5)
    def arr(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", linewidth=1.0))
    arr(0.22, 0.85, 0.30, 0.85)
    arr(0.22, 0.62, 0.30, 0.62)
    arr(0.50, 0.85, 0.55, 0.78)
    arr(0.50, 0.62, 0.55, 0.70)
    arr(0.22, 0.39, 0.55, 0.45)
    arr(0.77, 0.72, 0.80, 0.65)
    arr(0.77, 0.43, 0.80, 0.55)
    arr(0.66, 0.66, 0.66, 0.50)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("PyroPredict system architecture", loc="left")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "architecture.png", dpi=200)
    fig.savefig(FIGS_DIR / "architecture.pdf")
    plt.close(fig)


def main():
    fig_architecture()
    fig_landscape_and_spread()
    fig_forecast_accuracy()
    fig_evacuation()
    fig_resources()
    print(f"Wrote figures to {FIGS_DIR}")


if __name__ == "__main__":
    main()
