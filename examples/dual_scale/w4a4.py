"""Calibration-free accuracy evaluation for Wan2.2 and Qwen3. Uses BF16 linear operations."""

import argparse
import math
import re
from pathlib import Path

import torch

from auto_round.data_type.dual_scale import _round, quantize


def activation(x, dual):
    """Apply a dynamic scale per token and K group without materializing packed bytes."""
    width = 128 if dual else 32
    if x.shape[-1] % width:
        raise ValueError("Groups must not cross token boundaries")
    values = x.float().abs().reshape(-1, width // 32, 32)
    peak = values.amax(-1, keepdim=True) / 6
    outer = peak.amax(1, keepdim=True).clamp_min(1e-30) if dual else 1.0
    scale = outer * torch.exp2((peak / outer).log2().ceil().clamp(-127, 127))
    scale = torch.where(peak > 0, scale, 1.0)
    return (_round(values / scale) * scale).reshape_as(x).copysign_(x).to(x.dtype)


def prepare(blocks, weight, act):
    def hook(module, args):
        return (activation(args[0], act == "dual"), *args[1:])

    for block in blocks:
        for layer in block.modules():
            if not isinstance(layer, torch.nn.Linear):
                continue
            if weight != "bf16":
                for rows in layer.weight.split(1024):
                    rows.copy_(quantize(rows, 128 if weight == "dual" else 0, 8).decode())
            if act != "bf16":
                layer.register_forward_pre_hook(hook)


def qwen(args):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(pq.read_table(args.test)["text"].to_pylist())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    ids = ids[: len(ids) // 2048 * 2048].view(-1, 2048).cuda()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval().cuda()
    prepare([model.model.layers], args.weight, args.act)
    total = 0.0
    for batch in ids.split(4):
        pred = model(input_ids=batch, use_cache=False).logits
        total += torch.nn.functional.cross_entropy(
            pred[:, :-1].float().reshape(-1, pred.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum"
        ).item()
        del pred
    print(args.weight, args.act, len(ids), len(ids) * 2047, math.exp(total / (len(ids) * 2047)))


def wan(args):
    import numpy as np
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.utils import export_to_video

    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    prepare([pipe.transformer.blocks, pipe.transformer_2.blocks], args.weight, args.act)
    pipe.vae.float()
    card = (Path(args.model) / "README.md").read_text()
    cases = [
        (
            "garden",
            "A fluffy orange cat walking along a sunlit garden path among blue flowers, tail swaying, cinematic tracking shot, realistic detailed fur.",
            "blurry, distorted, static, watermark, text, extra legs",
            480,
            832,
            33,
            30,
        ),
        (
            "boxing",
            re.search(r'^prompt = "(Two anthropomorphic cats.*)"$', card, re.MULTILINE)[1],
            re.search(r'^negative_prompt = "(.*)"$', card, re.MULTILINE)[1],
            720,
            1280,
            81,
            40,
        ),
    ]
    run = f"{args.weight}_{args.act}"
    out = args.output / run
    out.mkdir(parents=True, exist_ok=True)
    for name, pos, neg, height, width, frames, steps in cases:
        if name == "boxing":
            pipe.vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32).cuda()
        first = []
        step = pipe.scheduler.step

        def capture(pred, *inputs, **kwargs):
            if not first:
                first.append(pred.float().cpu().numpy())
            return step(pred, *inputs, **kwargs)

        pipe.scheduler.step = capture
        try:
            rgb = pipe(
                prompt=pos,
                negative_prompt=neg,
                height=height,
                width=width,
                num_frames=frames,
                num_inference_steps=steps,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                generator=torch.Generator(device="cuda").manual_seed(42),
            ).frames[0]
        finally:
            pipe.scheduler.step = step
        export_to_video(rgb, str(out / f"{name}.mp4"), fps=16)
        if run == "bf16_bf16":
            np.save(out / f"{name}.npy", rgb)
            np.save(out / f"{name}_cfg.npy", first[0])
        else:
            ref = args.output / "bf16_bf16"
            y = np.load(ref / f"{name}_cfg.npy")
            diff = rgb - np.load(ref / f"{name}.npy", mmap_mode="r")
            nmse = np.square(first[0] - y).sum(dtype=np.float64) / np.square(y).sum(dtype=np.float64)
            print(run, name, -10 * np.log10(np.square(diff).mean(dtype=np.float64)), nmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["qwen", "wan"])
    parser.add_argument("model")
    parser.add_argument("weight", choices=["bf16", "mx", "dual"])
    parser.add_argument("act", choices=["bf16", "mx", "dual"])
    parser.add_argument("--test", type=Path, help="WikiText-2 raw test parquet")
    parser.add_argument("--output", type=Path, default=Path("wan-results"))
    args = parser.parse_args()
    if args.task == "qwen" and args.test is None:
        parser.error("Qwen requires --test")
    with torch.no_grad():
        (wan if args.task == "wan" else qwen)(args)
