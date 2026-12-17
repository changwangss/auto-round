"""Summarize trajectory.py output, validate the control runs and build a 3x2 preview."""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, case):
    folder = root / case
    labels = ["BF16 / BF16", "MX / MX", "Dual / Dual", "BF16 / Dual", "Dual / BF16", "MX / Dual"]
    names = list("ABCDEF")
    runs = names + ["TF_MX", "TF_DUAL"]
    traces = {n: read(folder / f"{n}_steps.csv") for n in runs}
    length = 30 if case == "garden" else 40
    stages = np.array([r["expert"] for r in traces["A"]])
    videos = {n: np.load(folder / f"{n}.npy", mmap_mode="r") for n in names}
    summary = []
    for n, steps in traces.items():
        if len(steps) != length or [s["timestep"] for s in steps] != [s["timestep"] for s in traces["A"]]:
            raise ValueError("Inconsistent schedules")
        blocks = read(folder / f"{n}_blocks.csv")
        if len(blocks) != length * 40 or not np.isfinite([float(b["nmse"]) for b in blocks]).all():
            raise ValueError("Incomplete block trace")
        if n.startswith("TF") and any(float(s["input_nmse"]) for s in steps):
            raise ValueError("Teacher forcing mismatch")
        row = dict(case=case, run=n)
        for stage in ("high", "low"):
            idx = np.flatnonzero(stages == stage)
            row[f"{stage}_steps"] = len(idx)
            row[f"{stage}_cfg_mean"] = np.mean([float(steps[i]["cfg_nmse"]) for i in idx])
            row[f"{stage}_post_last"] = steps[idx[-1]].get("post_nmse", "")
        row.update(mae="", psnr="")
        if n in names and n != "A":
            delta = videos[n] - videos["A"]
            row["mae"] = np.abs(delta).mean(dtype=np.float64)
            row["psnr"] = -10 * np.log10(np.square(delta).mean(dtype=np.float64))
            del delta
        summary.append(row)
    for a, b in [("A", "D"), ("B", "F"), ("C", "E")]:
        for i in np.flatnonzero(stages == "high"):
            if traces[a][i]["post_nmse"] != traces[b][i]["post_nmse"]:
                print("High-stage mismatch", case, a, b, i + 1)
    write(folder / "summary.csv", summary)
    font = ImageFont.load_default(size=20)
    with imageio.get_writer(str(folder / "comparison.mp4"), fps=16, quality=9) as writer:
        for i in range(len(videos["A"])):
            canvas = Image.new("RGB", (1536, 672))
            for j, n in enumerate(names):
                x, y = (j % 3) * 512, (j // 3) * 336
                pixels = np.rint(videos[n][i] * 255).astype(np.uint8)
                frame = Image.fromarray(pixels)
                frame.thumbnail((512, 296))
                canvas.paste(frame, (x, y + 36))
                ImageDraw.Draw(canvas).text((x + 10, y + 5), f"{n}   {labels[j]}", font=font)
            if i == len(videos["A"]) // 2:
                canvas.save(folder / "middle.png")
            writer.append_data(np.asarray(canvas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("case", choices=["garden", "boxing"])
    args = parser.parse_args()
    analyze(args.root, args.case)
