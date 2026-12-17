"""Run six expert ablations and two BF16-input replays on eight CUDA devices."""

import argparse
import copy
import csv
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

from auto_round.data_type.dual_scale import quantize

# (high noise, low noise). None keeps BF16, 0 selects MX, 128 adds an outer scale.
JOBS = dict(
    A=(None, None), B=(0, 0), C=(128, 128), D=(None, 128), E=(128, None), F=(0, 128), TF_MX=(0, 0), TF_DUAL=(128, 128)
)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def clone(module, device):
    # Transfer parameters directly. The CPU pipeline stays read-only across workers.
    memo = {id(p): torch.nn.Parameter(p.detach().to(device), requires_grad=False) for p in module.parameters()}
    return copy.deepcopy(module, memo).to(device)


def metrics(value, ref):
    x = value.flatten(1).float()
    y = ref.to(value.device).flatten(1).float()
    nmse = (x - y).square().sum(1) / y.square().sum(1).clamp_min(1e-30)
    cosine = torch.nn.functional.cosine_similarity(x, y, dim=1)
    return torch.stack((nmse, cosine), dim=1).cpu().tolist()


@torch.no_grad()
def worker(index, base, inputs, output):
    name = list(JOBS)[index]
    replay = name.startswith("TF")
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    experts = []
    weights = []
    for tag, source, group in zip(("high", "low"), (base.transformer, base.transformer_2), JOBS[name]):
        expert = clone(source, device)
        experts.append(expert)
        if group is not None:
            for key, layer in expert.blocks.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    w = layer.weight
                    restored = quantize(w, group, 8).decode().to(w.dtype)
                    weights.append(
                        (tag, key, ((w.float() - restored.float()).square().sum(), w.float().square().sum()))
                    )
                    w.copy_(restored)
    if weights:
        write_csv(
            output / f"{name}_weights.csv",
            [dict(expert=tag, layer=k, sse=a.item(), energy=b.item()) for tag, k, (a, b) in weights],
        )
    print(name, "weights ready", flush=True)
    for case, vae, embeds, initial, steps, refs, events in inputs:
        folder = output / case
        pipe = WanPipeline(
            tokenizer=None,
            text_encoder=None,
            vae=clone(vae, device).float(),
            scheduler=copy.deepcopy(base.scheduler),
            transformer=experts[0],
            transformer_2=experts[1],
            boundary_ratio=base.config.boundary_ratio,
            expand_timesteps=base.config.expand_timesteps,
        )
        pipe.set_progress_bar_config(disable=True)
        # Only the conditional pass. Sample all channels at every 256th token.
        samples = []
        handles = []

        def tap(module, args, result):
            if len(samples) < len(experts[0].blocks):
                samples.append(result[0, ::256].contiguous())

        for expert in experts:
            for block in expert.blocks:
                handles.append(block.register_forward_hook(tap))
        original_step = pipe.scheduler.step
        rows = []
        layers = []

        def step(pred, t, x, return_dict=False):
            i = len(rows)
            blocks = torch.stack(samples)
            samples.clear()
            if not replay:
                post = original_step(pred, t, x, return_dict=False)[0]
            if name == "A":
                refs[i] = (int(t), x.cpu(), pred.cpu(), post.cpu(), blocks.cpu())
                events[i].set()
            if not events[i].wait(timeout=1800):
                raise TimeoutError("Reference run stalled")
            ts, ref_x, ref_pred, ref_post, ref_blocks = refs[i]
            if ts != int(t):
                raise ValueError("Schedules differ")
            if replay:
                if not torch.equal(x, ref_x.to(device)):
                    raise ValueError("Replay input mismatch")
                # No quantized history is carried into the next teacher-forced call.
                post = ref_post.to(device)
            tag = "high" if ts >= base.config.boundary_ratio * pipe.scheduler.config.num_train_timesteps else "low"
            row = dict(step=i + 1, timestep=ts, expert=tag)
            for key, v, r in (("input", x, ref_x), ("cfg", pred, ref_pred), ("post", post, ref_post)):
                if replay and key == "post":
                    continue
                row[key + "_nmse"], row[key + "_cos"] = metrics(v, r)[0]
            rows.append(row)
            for j, (error, cos) in enumerate(metrics(blocks, ref_blocks)):
                layers.append(dict(step=i + 1, timestep=ts, expert=tag, block=j, nmse=error, cosine=cos))
            if i % 5 == 0 or i + 1 == steps:
                print(case, name, i + 1, tag, row["cfg_nmse"], flush=True)
            return (post,)

        pipe.scheduler.step = step
        try:
            result = pipe(
                prompt_embeds=embeds[0].to(device),
                negative_prompt_embeds=embeds[1].to(device),
                latents=initial.to(device),
                height=initial.shape[-2] * 8,
                width=initial.shape[-1] * 8,
                num_frames=(initial.shape[2] - 1) * 4 + 1,
                num_inference_steps=steps,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                output_type="latent" if replay else "np",
            )
        finally:
            for handle in handles:
                handle.remove()
        write_csv(folder / f"{name}_steps.csv", rows)
        write_csv(folder / f"{name}_blocks.csv", layers)
        if not replay:
            frames = result.frames[0]
            np.save(folder / f"{name}.npy", frames)
            export_to_video(frames, str(folder / f"{name}.mp4"), fps=16)
        print(case, name, "done", flush=True)


@torch.no_grad()
def run(base, output, model=None):
    if model is None:
        model = Path(base.config._name_or_path)
    card = (model / "README.md").read_text()
    prompt = re.search(r'^prompt = "(Two anthropomorphic cats.*)"$', card, re.MULTILINE)[1]
    negative = re.search(r'^negative_prompt = "(.*)"$', card, re.MULTILINE)[1]
    fp32 = AutoencoderKLWan.from_pretrained(str(model), subfolder="vae", torch_dtype=torch.float32)
    cases = [
        (
            "garden",
            "A fluffy orange cat walking along a sunlit garden path among blue flowers, tail swaying, cinematic tracking shot, realistic detailed fur.",
            "blurry, distorted, static, watermark, text, extra legs",
            480,
            832,
            33,
            30,
            base.vae,
        ),
        ("boxing", prompt, negative, 720, 1280, 81, 40, fp32),
    ]
    base.text_encoder.to("cuda:0")
    inputs = []
    for case, pos, neg, h, w, n, steps, vae in cases:
        (output / case).mkdir(exist_ok=True, parents=True)
        embeds = base.encode_prompt(pos, neg, max_sequence_length=512, device=torch.device("cuda:0"))
        initial = base.prepare_latents(
            1, 16, h, w, n, torch.float32, torch.device("cuda:0"), torch.Generator(device="cuda:0").manual_seed(42)
        )
        inputs.append(
            (
                case,
                vae,
                [e.cpu() for e in embeds],
                initial.cpu(),
                steps,
                [None] * steps,
                [Event() for _ in range(steps)],
            )
        )
    print("Shared inputs ready", flush=True)
    with ThreadPoolExecutor(max_workers=len(JOBS)) as pool:
        futures = [pool.submit(worker, i, base, inputs, output) for i in range(len(JOBS))]
        try:
            for future in as_completed(futures):
                future.result()
        except Exception:
            for *_, events in inputs:
                for event in events:
                    event.set()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(WanPipeline.from_pretrained(str(args.model), torch_dtype=torch.bfloat16), args.output, args.model)
