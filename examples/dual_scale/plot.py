"""Plot model predictions, accumulated latent error and sampled conditional block outputs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from analyze import read


def plot(folder):
    colors = {"B": "#2968bd", "C": "#db551d", "D": "#008772", "E": "#934cab", "F": "#9c751c"}
    labels = {
        "B": "B   MX / MX",
        "C": "C   Dual / Dual",
        "D": "D   BF16 / Dual",
        "E": "E   Dual / BF16",
        "F": "F   MX / Dual",
    }
    traces = {n: read(folder / f"{n}_steps.csv") for n in [*colors, "TF_MX", "TF_DUAL"]}
    high = sum(row["expert"] == "high" for row in traces["B"])
    x = np.arange(1, len(traces["B"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, title in zip(
        axes.flat,
        [
            "Guided prediction on shared BF16 inputs",
            "Guided prediction on each run's inputs",
            "Accumulated latent error after each step",
            "Conditional block outputs on BF16 inputs",
        ],
    ):
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        ax.set_ylabel("NMSE")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        if ax != axes[1, 1]:
            ax.axvspan(0.5, high + 0.5, color="#eff2f7")
            ax.set_xlim(0.5, len(x) + 0.5)
            ax.set_xlabel("Denoising step")
    for name, tag in [("TF_MX", "B"), ("TF_DUAL", "C")]:
        axes[0, 0].plot(x, [float(r["cfg_nmse"]) for r in traces[name]], color=colors[tag])
        err = np.array([float(r["nmse"]) for r in read(folder / f"{name}_blocks.csv")]).reshape(len(x), 40)
        for section, style in [(err[:high], "-"), (err[high:], "--")]:
            axes[1, 1].plot(np.arange(40), section.mean(0), style, color=colors[tag])
    axes[1, 1].set_xlabel("Block index    /    solid high noise, dashed low noise")
    for n, color in colors.items():
        for ax, key in [(axes[0, 1], "cfg_nmse"), (axes[1, 0], "post_nmse")]:
            ax.plot(x, [float(r[key]) for r in traces[n]], label=labels[n], color=color)
    fig.suptitle(
        f"Wan 2.2    /    {folder.name.title()}    /    seed 42", fontsize=17, fontweight="bold", x=0.06, ha="left"
    )
    fig.text(0.06, 0.926, f"Labels show high / low expert precision. Shading marks the first {high} high-noise steps.")
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.91), pad=1.6)
    fig.savefig(folder / "trajectory.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
