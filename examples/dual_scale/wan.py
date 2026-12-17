"""Compare Wan 2.2 T2V with identical noise and BF16 compute on one GPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import WanPipeline
from diffusers.utils import export_to_video


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=["bf16", "mx", "dual"])
    parser.add_argument("--group", type=int, default=128)
    parser.add_argument(
        "--export", type=Path, help="Directory for packed Linear weights. Keep the base model for all other parameters."
    )
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
    args.output.mkdir(exist_ok=True, parents=True)
    pipe = WanPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.to(torch.float32)
    stats = {}
    if args.mode != "bf16":
        from auto_round.data_type.dual_scale import quantize

        for expert in ("transformer", "transformer_2"):
            errors = []
            for key, layer in getattr(pipe, expert).blocks.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    weight = layer.weight
                    packed = quantize(weight, group=args.group if args.mode == "dual" else 0, search=8)
                    if args.export:
                        packed.save(args.export / f"{expert}.blocks.{key}.weight.safetensors")
                    restored = packed.decode().to(weight.dtype)
                    errors.append(
                        torch.stack([(weight.float() - restored.float()).square().sum(), weight.float().square().sum()])
                    )
                    weight.copy_(restored)
            diff, norm = torch.stack(errors).sum(0).tolist()
            stats[expert] = dict(layers=len(errors), nmse=diff / norm)
            print(stats, flush=True)
    name = args.mode + (str(args.group) if args.mode == "dual" else "")
    base = args.output / name
    base.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    frames = pipe(
        prompt="A fluffy orange cat walking along a sunlit garden path among blue flowers, tail swaying, cinematic tracking shot, realistic detailed fur.",
        negative_prompt="blurry, distorted, static, watermark, text, extra legs",
        width=832,
        height=480,
        num_frames=33,
        num_inference_steps=30,
        guidance_scale=4.0,
        guidance_scale_2=3.0,
        generator=torch.Generator(device="cuda").manual_seed(42),
    ).frames[0]
    np.save(base.with_suffix(".npy"), np.asarray(frames))
    export_to_video(frames, str(base.with_suffix(".mp4")), fps=16)


if __name__ == "__main__":
    main()
