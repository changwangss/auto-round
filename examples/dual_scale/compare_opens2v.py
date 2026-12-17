"""Compare a new OpenS2V calibration to reference, uncalibrated and previous E outputs."""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compare(reference, previous, current, case):
    paths = [reference / case / "A.npy", previous / case / "A.npy", previous / case / "E.npy", current / case / "E.npy"]
    labels = ["BF16", "Dual 128 MSE", "E   Original   /   3 prompts", "E   OpenS2V   /   16 prompts   /   LR x 0.2"]
    videos = [np.load(p, mmap_mode="r") for p in paths]
    if not all(v.shape == videos[0].shape and v.dtype == np.float32 for v in videos):
        raise ValueError("Expected matching RGB videos in float32")
    rows = []
    for name, video in zip(["mse", "original", "opens2v"], videos[1:]):
        diff = video - videos[0]
        mae = np.abs(diff).mean(dtype=np.float64)
        psnr = -10 * np.log10(np.square(diff).mean(dtype=np.float64))
        if not np.isfinite(psnr):
            raise ValueError("Invalid PSNR")
        rows.append([case, name, mae, psnr])
        del diff
    folder = current / case
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "method", "mae", "psnr"])
        writer.writerows(rows)
    font = ImageFont.load_default(size=23)
    with imageio.get_writer(str(folder / "comparison.mp4"), fps=16, quality=7) as writer:
        for i, frames in enumerate(zip(*videos)):
            canvas = Image.new("RGB", (1280, 832))
            for j, (label, frame) in enumerate(zip(labels, frames)):
                x, y = j % 2 * 640, j // 2 * 416
                ImageDraw.Draw(canvas).text((x + 14, y + 7), label, font=font)
                pixels = Image.fromarray(np.rint(frame * 255).astype(np.uint8))
                pixels.thumbnail((640, 370))
                canvas.paste(pixels, (x, y + 40))
            writer.append_data(np.asarray(canvas))
            if i == len(videos[0]) // 2:
                canvas.save(folder / "middle.png")
    print(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("reference", "previous", "current"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("case", choices=["garden", "boxing"])
    args = parser.parse_args()
    compare(args.reference, args.previous, args.current, args.case)
