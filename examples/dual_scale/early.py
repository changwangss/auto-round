"""Wan high-noise calibration with dual-scale E2M1 rounding and AutoRound SignSGD."""

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

from auto_round.algorithms.quantization.sign_round.sign_sgd import SignSGD
from auto_round.data_type.dual_scale import LEVELS, quantize, unpack

PROMPTS = [
    "Waves break on a shore under a pink sky as the camera slowly pans right.",
    "A cyclist pedals past colorful buildings on a sunny morning, tracking shot.",
    "A brown dog leaps over a fallen log in a forest, natural daylight.",
]
PLANS = {"B": (8, 3), "C": (40, 8), "D": (40, 13), "E": (40, 13)}
CHECKS = (0, 10, 25, 50)


class Rounded:
    """Freeze inner exponents and learn adjacent E2M1 decisions and relative outer scales."""

    @torch.no_grad()
    def __init__(self, w):
        packed = quantize(w, 128, 8)
        self.dtype = w.dtype
        self.shape = w.shape
        scale = torch.exp2(packed.e8m0.float() - 127).reshape(-1, 4, 1) * packed.outer.reshape(-1, 1, 1)
        normalized = w.float().abs().reshape(-1, 4, 32) / scale
        levels = w.new_tensor(LEVELS, dtype=torch.float32)
        idx = (unpack(packed.data) & 7).long().reshape_as(normalized)
        # Select the adjacent pair around the original value, preserving nearest-even ties.
        left = (idx - (normalized < levels[idx]).long()).clamp(0, 6)
        lo, hi = levels[left], levels[left + 1]
        fraction = ((normalized - lo) / (hi - lo) - 0.5).clamp(-0.5, 0.5)
        margin = torch.where(idx == left, fraction.clamp_max(-1e-6), fraction.clamp_min(1e-6))
        signed = scale * torch.where(w.reshape_as(normalized) < 0, -1.0, 1.0)
        self.lo = (lo * signed).reshape(-1, 128)
        self.hi = (hi * signed).reshape(-1, 128)
        self.delta = torch.nn.Parameter(margin.reshape(-1, 128))
        self.gain = torch.nn.Parameter(torch.ones_like(self.lo[:, :1]))

    def value(self):
        fixed = torch.where(self.delta >= 0, self.hi, self.lo)
        if torch.is_grad_enabled():
            fixed = fixed + (self.delta - self.delta.detach()) * (self.hi - self.lo)
        return (fixed * self.gain).reshape(self.shape).to(self.dtype)


@torch.no_grad()
def collect(pipe, job, prompts=PROMPTS):
    count, keep = PLANS[job]
    cache = []

    def capture(module, args):
        cache.append(args)

    hook = pipe.transformer.blocks[0].register_forward_pre_hook(capture)
    try:
        for j, prompt in enumerate(prompts):

            def stop(p, i, t, state):
                if i + 1 == keep:
                    p._interrupt = True
                return {}

            pipe(
                prompt=prompt,
                negative_prompt="blur, text, watermark",
                height=256,
                width=448,
                num_frames=9,
                generator=torch.Generator(device="cuda").manual_seed(700 + j),
                num_inference_steps=count,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                output_type="latent",
                callback_on_step_end=stop,
            )
    finally:
        hook.remove()
    assert len(cache) == 2 * len(prompts) * keep
    print("calibration", pipe.scheduler.timesteps[:keep].tolist(), len(cache), flush=True)
    # Keep both CFG branches together. Rotary tables have no batch dimension.
    return [tuple(torch.cat((a[k], b[k])) for k in range(3)) + (a[3],) for a, b in zip(cache[::2], cache[1::2])]


def schedule(job, seed, iterations=50, samples=None):
    if samples is None:
        samples = len(PROMPTS)
    keep = PLANS[job][1]
    freq = ([4] * 3 + [2] * 3 + [1] * 7) if job == "E" else [1] * keep
    cycle = [t for t, w in enumerate(freq) for _ in range(w)]
    rng = random.Random(seed)
    stream = []
    while len(stream) < iterations:
        rng.shuffle(cycle)
        stream.extend(cycle)
    if samples > len(PROMPTS):
        # Cycle through every caption before reusing one. The timestep stream stays fixed.
        if samples > iterations:
            raise ValueError("Need at least one update per calibration prompt")
        prompt_ids = list(range(samples))
        rng.shuffle(prompt_ids)
        return [t + keep * prompt_ids[i % samples] for i, t in enumerate(stream[:iterations])]
    counts = [0] * keep
    order = []
    for t in stream[:iterations]:
        order.append(t + keep * ((counts[t] + seed) % samples))
        counts[t] += 1
    return order


def tune(block, cache, job, index, checks=CHECKS, lr=0.01, scale_lr=0.001):
    with torch.no_grad():
        targets = [block(*args) for args in cache]
    params = {
        k + ".weight": Rounded(layer.weight) for k, layer in block.named_modules() if isinstance(layer, torch.nn.Linear)
    }
    opt = SignSGD(
        [
            dict(params=[p.delta for p in params.values()], lr=lr),
            dict(params=[p.gain for p in params.values()], lr=scale_lr),
        ],
        lr=lr,
    )
    order = schedule(job, 17 + index, checks[-1], samples=len(cache) // PLANS[job][1])

    def error(i, weights):
        out = torch.func.functional_call(block, weights, cache[i])
        return (out.float() - targets[i].float()).square().mean() / targets[i].float().square().mean().clamp_min(1e-20)

    losses = {}
    best = float("inf")
    for step in range(checks[-1] + 1):
        if step in checks:
            with torch.no_grad():
                weights = {k: p.value() for k, p in params.items()}
                loss = torch.stack([error(i, weights) for i in range(len(cache))]).mean().item()
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite reconstruction loss")
                losses[step] = loss
                if loss < best:
                    best, selected, chosen = loss, step, weights
        if step == checks[-1]:
            break
        opt.zero_grad(set_to_none=True)
        for g, rate in zip(opt.param_groups, (lr, scale_lr)):
            g["lr"] = rate * (1 - step / checks[-1])
        with torch.enable_grad():
            loss = error(order[step], {k: p.value() for k, p in params.items()})
            loss.backward()
        opt.step()
    with torch.no_grad():
        for key, w in chosen.items():
            block.get_parameter(key).copy_(w)
    return [(t, *args[1:]) for args, t in zip(cache, targets)], dict(block=index, loss=losses, selected=selected)


@torch.no_grad()
def run(pipe, path, out, job, *, manifest=None, samples=16, lr=0.01, scale_lr=0.001):
    out.mkdir(exist_ok=True, parents=True)
    pipe.transformer.requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    card = (path / "README.md").read_text()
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
    if job != "A":
        prompts = PROMPTS
        if manifest is not None:
            with manifest.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            if not 1 <= samples <= min(len(rows), CHECKS[-1]):
                raise ValueError("Invalid calibration prompt count")
            prompts = [row["caption"].strip() for row in rows[:samples]]
            if not all(prompts) or len(set(prompts)) != samples or any(case[1] in prompts for case in cases):
                raise ValueError("Empty, duplicate or evaluation prompt in calibration data")
            config = dict(
                job=job,
                samples=samples,
                lr=lr,
                scale_lr=scale_lr,
                iterations=CHECKS[-1],
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                ids=[row["id"] for row in rows[:samples]],
            )
            (out / f"{job}_config.json").write_text(json.dumps(config, indent=2))
        cache = collect(pipe, job, prompts)
        history = []
        for i, block in enumerate(pipe.transformer.blocks):
            cache, row = tune(block, cache, job, i, lr=lr, scale_lr=scale_lr)
            history.append(row)
            (out / f"{job}_loss.json").write_text(json.dumps(history, indent=2))
            print(job, row, flush=True)
        del cache
    for expert in ([pipe.transformer, pipe.transformer_2] if job == "A" else [pipe.transformer_2]):
        for layer in expert.blocks.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.copy_(quantize(layer.weight, 128, 8).decode())
    pipe.vae.float()
    for case, pos, neg, h, w, n, steps in cases:
        if case == "boxing":
            pipe.vae = AutoencoderKLWan.from_pretrained(str(path), subfolder="vae", torch_dtype=torch.float32).to(
                "cuda"
            )

        def progress(p, i, t, state):
            if i % 5 == 0:
                print(case, job, i + 1, int(t), flush=True)
            return {}

        frames = pipe(
            prompt=pos,
            negative_prompt=neg,
            height=h,
            width=w,
            num_frames=n,
            num_inference_steps=steps,
            guidance_scale=4.0,
            guidance_scale_2=3.0,
            generator=torch.Generator(device="cuda").manual_seed(42),
            callback_on_step_end=progress,
        ).frames[0]
        folder = out / case
        folder.mkdir(exist_ok=True)
        np.save(folder / f"{job}.npy", frames)
        export_to_video(frames, str(folder / f"{job}.mp4"), fps=16)
        print(case, job, "done", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("job", choices=list("ABCDE"))
    parser.add_argument("--manifest", type=Path, help="OpenS2V id/caption TSV")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--scale-lr", type=float, default=0.001)
    args = parser.parse_args()
    base = WanPipeline.from_pretrained(str(args.model), torch_dtype=torch.bfloat16).to("cuda")
    run(
        base,
        args.model,
        args.output,
        args.job,
        manifest=args.manifest,
        samples=args.samples,
        lr=args.lr,
        scale_lr=args.scale_lr,
    )
