"""Compare early.py trials with the saved BF16 references from trajectory.py."""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compare(folder, reference):
    videos = [np.load(reference / "A.npy", mmap_mode="r")] + [
        np.load(folder / f"{run}.npy", mmap_mode="r") for run in "ABCDE"
    ]
    labels = ["BF16", "A    Dual MSE", "B    Native 8", "C    First 8 of 40", "D    All 13 high", "E    Early weighted"]
    if not np.array_equal(videos[1], np.load(reference / "C.npy", mmap_mode="r")):
        raise ValueError("Dual MSE differs from the earlier ablation. Check model and seed.")
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "job", "mae", "psnr"])
        for name, video in zip("ABCDE", videos[1:]):
            diff = video - videos[0]
            writer.writerow(
                [
                    folder.name,
                    name,
                    np.abs(diff).mean(dtype=np.float64),
                    -10 * np.log10(np.square(diff).mean(dtype=np.float64)),
                ]
            )
            del diff
    font = ImageFont.load_default(size=21)
    with imageio.get_writer(str(folder / "comparison.mp4"), fps=16, quality=7) as writer:
        for i, frames in enumerate(zip(*videos)):
            canvas = Image.new("RGB", (1536, 672))
            for j, (label, frame) in enumerate(zip(labels, frames)):
                x, y = j % 3 * 512, j // 3 * 336
                ImageDraw.Draw(canvas).text((x + 12, y + 4), label, font=font)
                pixels = Image.fromarray(np.rint(frame * 255).astype(np.uint8))
                pixels.thumbnail((512, 296))
                canvas.paste(pixels, (x, y + 36))
            writer.append_data(np.asarray(canvas))
            if i == len(videos[0]) // 2:
                canvas.save(folder / "middle.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    compare(args.folder, args.reference)
