"""Compare the three pre-encode Wan outputs and write a labeled synchronized preview."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compare(folder, group):
    names = ["bf16", "mx", f"dual{group}"]
    videos = [np.load(folder / f"{name}.npy", mmap_mode="r") for name in names]
    ref = videos[0]
    if not all(v.shape == ref.shape and v.dtype == np.float32 and v.min() >= 0 and v.max() <= 1 for v in videos):
        raise ValueError("Expected matching float32 videos in [0,1]")
    for name, video in zip(names[1:], videos[1:]):
        delta = video - ref
        print(name, "RGB MAE", np.abs(delta).mean(), "PSNR", -10 * np.log10(np.square(delta).mean()))
    font = ImageFont.load_default(size=23)
    with imageio.get_writer(folder / f"comparison{group}.mp4", fps=16, quality=9) as writer:
        for frames in zip(*videos):
            canvas = Image.new("RGB", (3 * 512, 336))
            draw = ImageDraw.Draw(canvas)
            for index, (frame, label) in enumerate(zip(frames, ("BF16", "MXFP4", f"Dual MXFP4    K = {group}"))):
                x = 512 * index
                draw.text((x + 12, 6), label, font=font)
                pixels = np.rint(frame * 255).astype(np.uint8)
                canvas.paste(Image.fromarray(pixels).resize((512, 295)), (x, 36))
            writer.append_data(np.asarray(canvas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--group", type=int, default=128)
    args = parser.parse_args()
    compare(args.folder, args.group)
