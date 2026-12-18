"""Calibration-free accuracy evaluation for Wan2.2 and Qwen3. Uses BF16 linear operations."""

import argparse
import json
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


def select_hmt(scope, expert, name):
    """Wan blocks are ordered high noise first, low noise second."""
    if scope == "all":
        return True
    if not scope or expert != 0:
        return False
    return name.endswith(".attn1.to_v") or (scope == "high-vo" and name.endswith(".attn1.to_out.0"))


def prepare(blocks, weight, act, hmt=None, sign_seed=None):
    """Apply the same orthogonal rotation before quantizing each linear input and weight."""
    matrix = None
    if hmt:
        from auto_round.algorithms.transforms.hadamard.inplace.hooks import deterministic_hadamard_matrix

        device = next(blocks[0].parameters()).device
        matrix = deterministic_hadamard_matrix(128, device).float()
        torch.testing.assert_close(matrix @ matrix.T, torch.eye(128, device=device), atol=1e-5, rtol=1e-5)

    signs = {}
    if sign_seed is not None:
        if not hmt:
            raise ValueError("Sign flips require HMT")
        rng = torch.Generator(device=device).manual_seed(sign_seed)

    def rotate(x, layer):
        if layer in signs:
            x = x * signs[layer]
        if matrix is None:
            return x
        if x.shape[-1] % 128:
            raise ValueError("HMT requires complete groups of 128 input channels")
        return (x.reshape(-1, 128).float() @ matrix.T).reshape_as(x).to(x.dtype)

    rotated_layers = set()

    def hook(module, args):
        x = rotate(args[0], module) if module in rotated_layers else args[0]
        return (x if act == "bf16" else activation(x, act == "dual"), *args[1:])

    for expert, block in enumerate(blocks):
        for name, layer in block.named_modules():
            if not isinstance(layer, torch.nn.Linear):
                continue
            selected = select_hmt(hmt, expert, name)
            if selected:
                rotated_layers.add(layer)
                if sign_seed is not None and expert == 0:
                    signs[layer] = (
                        torch.randint(2, (layer.in_features,), generator=rng, device=device, dtype=layer.weight.dtype)
                        * 2
                        - 1
                    )
            if weight != "bf16" or selected:
                for rows in layer.weight.split(1024):
                    rotated = rotate(rows, layer) if selected else rows
                    rows.copy_(
                        rotated if weight == "bf16" else quantize(rotated, 128 if weight == "dual" else 0, 8).decode()
                    )
            if act != "bf16" or selected:
                layer.register_forward_pre_hook(hook)
    if hmt:
        if not rotated_layers:
            raise ValueError(f"No matching HMT layers for {hmt}")
        print("HMT layers", len(rotated_layers))


def qwen(args):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = "\n\n".join(pq.read_table(args.test)["text"].to_pylist())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    ids = ids[: len(ids) // 2048 * 2048].view(-1, 2048).cuda()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).eval().cuda()
    prepare([model.model.layers], args.weight, args.act, args.hmt)
    total = 0.0
    for batch in ids.split(4):
        pred = model(input_ids=batch, use_cache=False).logits
        total += torch.nn.functional.cross_entropy(
            pred[:, :-1].float().reshape(-1, pred.shape[-1]), batch[:, 1:].reshape(-1), reduction="sum"
        ).item()
        del pred
    print(args.weight, args.act, len(ids), len(ids) * 2047, math.exp(total / (len(ids) * 2047)))


def cfg_scores(pred, reference):
    """Score the original first guided prediction, before the scheduler update."""
    if pred.shape != reference.shape or pred.ndim != 5:
        raise ValueError("Expected matching [batch, channels, time, height, width] tensors")

    def nmse(x, y):
        return ((x - y).square().sum() / y.square().sum()).item()

    pool = torch.nn.functional.avg_pool2d
    x, y = pred.float(), reference.float()
    a, b = x[:, :, 0], y[:, :, 0]
    return {"global": nmse(x, y), "first": nmse(a, b), "spatial": nmse(pool(a, 4), pool(b, 4))}


class ProbeComplete(Exception):
    """Stop before updating the original scheduler."""


def wan(args):
    import numpy as np
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.utils import export_to_video

    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")

    def quantize_blocks():
        prepare([pipe.transformer.blocks, pipe.transformer_2.blocks], args.weight, args.act, args.hmt, args.sign_seed)

    if not args.bf16_steps:
        quantize_blocks()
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
    if args.hmt:
        run = f"hmt_{args.hmt}_{run}"
    if args.bf16_steps:
        run += f"_warm{args.bf16_steps}"
    if args.sign_seed is not None:
        run += f"_sign{args.sign_seed}"
    root = args.output if args.seed == 42 else args.output / f"seed_{args.seed}"
    out = root / run
    out.mkdir(parents=True, exist_ok=True)
    for name, pos, neg, height, width, frames, steps in cases:
        if args.scene != "both" and name != args.scene:
            continue
        if name == "boxing":
            pipe.vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32).cuda()
        first = []
        step = pipe.scheduler.step

        completed = 0

        def capture(pred, *inputs, **kwargs):
            nonlocal completed
            if args.probe_only:
                ref = np.load(root / "bf16_bf16" / f"{name}_cfg.npy")
                scores = cfg_scores(pred, torch.from_numpy(ref).to(pred.device))
                print(run, name, scores)
                (out / f"{name}_scores.json").write_text(json.dumps(scores, indent=2))
                raise ProbeComplete
            if not first:
                first.append(pred.float().cpu().numpy())
            result = step(pred, *inputs, **kwargs)
            completed += 1
            if completed == args.bf16_steps:
                quantize_blocks()
            return result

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
                generator=torch.Generator(device="cuda").manual_seed(args.seed),
            ).frames[0]
        except ProbeComplete:
            continue
        finally:
            pipe.scheduler.step = step
        export_to_video(rgb, str(out / f"{name}.mp4"), fps=16)
        if run == "bf16_bf16":
            np.save(out / f"{name}.npy", rgb)
            np.save(out / f"{name}_cfg.npy", first[0])
        else:
            ref = root / "bf16_bf16"
            y = np.load(ref / f"{name}_cfg.npy")
            diff = rgb - np.load(ref / f"{name}.npy", mmap_mode="r")
            nmse = np.square(first[0] - y).sum(dtype=np.float64) / np.square(y).sum(dtype=np.float64)
            print("Frame 1 PSNR (dB)", -10 * np.log10(np.square(diff[0]).mean(dtype=np.float64)))
            print(run, name, -10 * np.log10(np.square(diff).mean(dtype=np.float64)), nmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["qwen", "wan"])
    parser.add_argument("model")
    parser.add_argument("weight", choices=["bf16", "mx", "dual"])
    parser.add_argument("act", choices=["bf16", "mx", "dual"])
    parser.add_argument(
        "--hmt",
        nargs="?",
        const="all",
        choices=["all", "high-v", "high-vo"],
        help="Apply grouped Hadamard transforms to all block projections or selected Wan self-attention inputs",
    )
    parser.add_argument("--scene", choices=["both", "garden", "boxing"], default="both", help="Wan prompt selection")
    parser.add_argument("--test", type=Path, help="WikiText-2 raw test parquet")
    parser.add_argument("--output", type=Path, default=Path("wan-results"))
    parser.add_argument("--bf16-steps", type=int, default=0, help="Quantize after this many original garden steps")
    parser.add_argument("--sign-seed", type=int, help="Seed for high-noise expert per-layer input signs before HMT")
    parser.add_argument("--seed", type=int, default=42, help="Wan generation seed, independent of the sign seed")
    parser.add_argument("--probe-only", action="store_true", help="Score Wan CFG at the first original timestep")
    args = parser.parse_args()
    if args.task != "wan" and (args.seed != 42 or args.probe_only):
        parser.error("Generation seeds and CFG probes require Wan")
    if args.probe_only and (args.bf16_steps or (args.weight, args.act) == ("bf16", "bf16")):
        parser.error("Probe a quantized first step after generating a separate BF16 reference")
    if args.bf16_steps or args.sign_seed is not None:
        if (args.task, args.scene, args.hmt, args.weight, args.act) != ("wan", "garden", "all", "dual", "dual"):
            parser.error("Alignment runs require wan, dual dual, --scene garden and --hmt all")
        if not 0 <= args.bf16_steps < 30:
            parser.error("BF16 prefix must be between 0 and 29 steps")
    if args.task == "qwen" and args.hmt in ("high-v", "high-vo"):
        parser.error("Selective self-attention HMT requires Wan")
    if args.task == "qwen" and args.test is None:
        parser.error("Qwen requires --test")
    with torch.no_grad():
        (wan if args.task == "wan" else qwen)(args)
