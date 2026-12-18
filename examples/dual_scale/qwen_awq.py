"""AWQ channel scaling for Qwen3-32B MXFP4 W4A4 simulations.

The candidate grid follows AutoRound AWQ duo scaling. Search uses the
projection output MSE with both weights and inputs quantized. No clipping.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import pyarrow as pa
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer
from w4a4 import quantize


@torch.no_grad()
def collect(name, arrow, folder):
    if arrow is None:
        from datasets import load_dataset

        table = load_dataset(
            "NeelNanda/pile-10k", split="train", revision="127bfedcd5047750df5ccf3a12979a47bfa0bafa"
        ).data
    else:
        table = pa.ipc.open_stream(pa.memory_map(str(arrow))).read_all()
    tok = AutoTokenizer.from_pretrained(name)
    order = list(range(len(table)))
    random.Random(42).shuffle(order)
    samples = []
    for i in order:
        ids = tok.encode(table["text"][i].as_py(), add_special_tokens=False, truncation=True, max_length=512)
        if len(ids) == 512:
            samples.append(ids)
        if len(samples) == 128:
            break
    ids = torch.tensor(samples)
    assert ids.shape == (128, 512)
    print(time.ctime(), ids.shape, hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    model = AutoModel.from_pretrained(name, dtype=torch.bfloat16).eval().cuda()
    inputs = {}

    def save(key):
        def hook(m, args):
            x = args[0]
            if key not in inputs:
                inputs[key] = [torch.zeros(x.shape[-1], device=x.device), []]
            inputs[key][0].add_(x.float().abs().sum((0, 1)))
            inputs[key][1].append(x[:, ::32].contiguous())

        return hook

    for i, b in enumerate(model.layers):
        for label, m in [("qkv", b.self_attn.q_proj), ("gate_up", b.mlp.gate_proj), ("down", b.mlp.down_proj)]:
            m.register_forward_pre_hook(save(f"{i}_{label}"))
    for j, x in enumerate(ids.split(8)):
        model(input_ids=x.cuda(), use_cache=False)
        print("batch", j, time.ctime())
    assert len(inputs) == 192
    for k, (s, t) in inputs.items():
        x = torch.cat(t).flatten(0, 1)
        assert len(x) == 2048 and torch.isfinite(s).all()
        torch.save((s.cpu() / ids.numel(), x.cpu()), folder / (k + ".pt"))
    (folder / "ready").touch()
    print("ready", time.ctime())


@torch.no_grad()
def search(weight, mean, x, group):
    w = weight.float().abs().reshape(-1, 32)
    wm = (w / (w.amax(1, keepdim=True) + 1e-6)).reshape_as(weight).mean(0)
    del w
    target = x @ weight.T
    grid = [torch.ones_like(mean)]
    for i in range(19):
        ratio = i / 18
        s = (mean.pow(ratio) / (wm.pow(1 - ratio) + 1e-4)).clamp_min(1e-4)
        grid.append(s / (s.max() * s.min()).sqrt())
    loss = []
    q = torch.empty_like(weight)
    for scale in grid:
        inp = quantize((x.float() / scale).to(x.dtype), group, 0).decode().to(x.dtype)
        for src, dst in zip(weight.split(1024), q.split(1024)):
            scaled = (src.float() * scale).to(weight.dtype)
            dst.copy_(quantize(scaled, group, 8).decode())
        loss.append(((inp @ q.T).float() - target.float()).square().mean())
    loss = torch.stack(loss)
    assert torch.isfinite(loss).all()
    best = int(loss.argmin())
    return grid[best], best, loss.tolist()


@torch.no_grad()
def calibrate(model, folder, fmt):
    group = {"mx": 0, "dual": 128, "g512": 512}[fmt]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        with safe_open(model / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    names = {
        "qkv": ["self_attn." + k + "_proj" for k in ("q", "k", "v")],
        "gate_up": ["mlp.gate_proj", "mlp.up_proj"],
        "down": ["mlp.down_proj"],
    }
    for i in range(64):
        path = folder / f"{fmt}_{i}.safetensors"
        if path.exists():
            continue
        scales = {}
        results = {}
        for part, suffixes in names.items():
            keys = [f"model.layers.{i}.{k}.weight" for k in suffixes]
            weight = torch.cat([read(k) for k in keys])
            mean, x = torch.load(folder / f"{i}_{part}.pt", map_location="cuda", weights_only=True)
            s, best, errors = search(weight, mean, x, group)
            assert torch.isfinite(s).all() and (s > 0).all()
            results[part] = dict(index=best, loss=errors)
            scales[part] = s.cpu()
            del weight, mean, x
        path.with_suffix(".json").write_text(json.dumps(results))
        save_file(scales, str(path))
        print(i, [r["index"] for r in results.values()], time.ctime(), flush=True)


@torch.inference_mode()
def fold(model, folder, fmt):
    assert len(model.model.layers) == 64
    for i, block in enumerate(model.model.layers):
        attn, mlp = block.self_attn, block.mlp
        s = load_file(str(Path(folder) / f"{fmt}_{i}.safetensors"), device="cuda:0")
        q, g, d = s["qkv"], s["gate_up"], s["down"]
        assert q.shape == g.shape == (5120,) and d.shape == (25600,)
        assert mlp.gate_up_proj.weight.shape == (51200, 5120)
        assert attn.qkv_proj.weight.shape == (10240, 5120)
        block.input_layernorm.weight.div_(q)
        attn.qkv_proj.weight.mul_(q)
        block.post_attention_layernorm.weight.div_(g)
        mlp.gate_up_proj.weight.mul_(g)
        mlp.gate_up_proj.weight[25600:].div_(d[:, None])
        mlp.down_proj.weight.mul_(d)
    return len(model.model.layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local BF16 Qwen3-32B model directory")
    parser.add_argument("stage", choices=["collect", "mx", "dual", "g512"], help="dual uses K=128 and g512 uses K=512")
    parser.add_argument("--folder", type=Path, default=Path("awq"))
    parser.add_argument("--arrow", type=Path, help="Optional Pile-10k training Arrow file")
    args = parser.parse_args()
    if args.stage == "collect":
        args.folder.mkdir(exist_ok=True, parents=True)
        if any(args.folder.iterdir()):
            parser.error("Choose an empty directory for a new calibration set")
        collect(args.model, args.arrow, args.folder)
    else:
        if not (args.folder / "ready").is_file():
            parser.error("Run collect before searching for scales")
        calibrate(args.model, args.folder, args.stage)


if __name__ == "__main__":
    main()
