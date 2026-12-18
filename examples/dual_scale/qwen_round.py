"""Blockwise AutoRound adaptation for Qwen3-32B dual-scale MXFP4."""

import hashlib
import json
import random
import time
from pathlib import Path

import torch
import triton
import triton.language as tl
from qwen_tasks import qdq
from safetensors.torch import load_file, save_file
from triton.language.extra.cuda import libdevice
from w4a4 import quantize

from auto_round.algorithms.quantization.sign_round.sign_sgd import SignSGD


@triton.jit
def _render(W, BASE, OFFSET, S):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(BASE + i)
    d = tl.load(OFFSET + i).to(tl.float32)
    idx = tl.abs(libdevice.rint(x + tl.maximum(-0.499, tl.minimum(d, 0.499))))
    val = tl.where(idx <= 4, idx * 0.5, tl.where(idx <= 6, idx - 2, 6.0))
    scale = tl.load(S + i // 32)
    tl.store(W + i, tl.where(x < 0, -val, val) * scale)


@torch.no_grad()
def initialize(w):
    base = torch.empty_like(w, dtype=torch.float32)
    scale = torch.empty((w.shape[0], w.shape[1] // 32), device=w.device)
    for t, u, v in zip(w.split(1024), base.split(1024), scale.split(1024)):
        p = quantize(t, 128, 8)
        v.copy_((torch.exp2(p.e8m0.float() - 127).reshape(-1, 4) * p.outer.reshape(-1, 1)).reshape_as(v))
        a = (t.float().abs().reshape(-1, 32) / v.reshape(-1, 1)).reshape_as(t)
        u.copy_(torch.where(a < 2, a * 2, torch.where(a < 4, a + 2, a * 0.5 + 4)).clamp_max(7).copysign(t))
        t.copy_(p.decode())
    offset = torch.zeros_like(w)
    assert w.is_contiguous() and w.numel() % 1024 == 0
    check = torch.empty_like(w)
    _render[(w.numel() // 1024,)](check, base, offset, scale)
    torch.testing.assert_close(check, w, rtol=0, atol=0)
    return base, offset, scale


class Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return qdq(x, 128)

    @staticmethod
    def backward(ctx, grad):
        return grad


@torch.no_grad()
def smooth(b, folder, i):
    s = load_file(str(Path(folder) / f"dual_{i}.safetensors"), device="cuda:0")
    q, g, d = s["qkv"], s["gate_up"], s["down"]
    b.input_layernorm.weight.div_(q)
    for m in [b.self_attn.q_proj, b.self_attn.k_proj, b.self_attn.v_proj]:
        m.weight.mul_(q)
    b.post_attention_layernorm.weight.div_(g)
    b.mlp.gate_proj.weight.mul_(g)
    b.mlp.up_proj.weight.mul_(g).div_(d[:, None])
    b.mlp.down_proj.weight.mul_(d)


def train_block(b, x, target, rope):
    mods = [m for m in b.modules() if isinstance(m, torch.nn.Linear)]
    assert len(mods) == 7
    # Update offsets in E2M1 index space. The positive scale and bin width
    # preserve gradient signs under the straight-through approximation.
    states = {}
    for m in mods:
        states[m.weight] = initialize(m.weight)
        m.weight.requires_grad_(True)
        m.register_forward_pre_hook(lambda mod, args: (Activation.apply(args[0]),))
    optimizer = SignSGD([s[1] for s in states.values()], lr=0.01)

    def loss(ix):
        y = b(x[ix], position_embeddings=rope)
        return (y.float() - target[ix].float()).square().mean()

    best = float("inf")
    scores = []
    for step in range(41):
        if step % 10 == 0:
            with torch.no_grad():
                val = loss(slice(112, 128)).item()
                assert 0 <= val < float("inf")
                scores.append(val)
                if val < best:
                    best = val
                    snapshot = [w.clone() for w in states]
        if step == 40:
            break
        ix = torch.randperm(112)[:4]
        loss(ix).backward()
        optimizer.param_groups[0]["lr"] = 0.01 * (1 - step / 40)
        for w, (_, d, _) in states.items():
            d.grad = w.grad
            w.grad = None
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for w, (u, d, v) in states.items():
            _render[(w.numel() // 1024,)](w, u, d, v)
    with torch.no_grad():
        for w, t in zip(states, snapshot):
            w.copy_(t)
            w.requires_grad_(False)
    return scores


def run(name, arrow, out, awq=None):
    import pyarrow as pa
    from transformers import AutoModel, AutoTokenizer

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output directory for this calibration run")
    torch.manual_seed(42)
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
    assert (
        hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        == "cb9bed396dc4c04ab90f8fcf2d3f97fd7f2549529218c5fd64ed93cde4293794"
    )
    print("loading", time.ctime())
    model = (
        AutoModel.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="sdpa")
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    x = model.embed_tokens(ids.cuda())
    rope = model.rotary_emb(x, torch.arange(512, device="cuda")[None])
    # Each block sees the exact BF16 inputs from the previous reference block.
    for i, b in enumerate(model.layers):
        path = out / f"{i}.safetensors"
        with torch.no_grad():
            y = torch.cat([b(t, position_embeddings=rope) for t in x.split(8)])
        if awq:
            smooth(b, awq, i)
        scores = train_block(b, x, y, rope)
        print(i, scores, time.ctime(), flush=True)
        path.with_suffix(".json").write_text(json.dumps(scores))
        save_file(b.state_dict(), str(path.with_suffix(".tmp")))
        path.with_suffix(".tmp").replace(path)
        x = y
    (out / "method.txt").write_text("awq_ar128" if awq else "ar128")


@torch.no_grad()
def install(model, folder):
    count = 0

    def hook(m, args):
        return (qdq(args[0], 128), *args[1:])

    for i, b in enumerate(model.model.layers):
        saved = load_file(str(Path(folder) / f"{i}.safetensors"), device="cuda:0")
        for k in ("input_layernorm", "post_attention_layernorm"):
            getattr(b, k).weight.copy_(saved[k + ".weight"])
        for m, names in [
            (b.self_attn.qkv_proj, ["self_attn." + k + "_proj" for k in "qkv"]),
            (b.self_attn.o_proj, ["self_attn.o_proj"]),
            (b.mlp.gate_up_proj, ["mlp.gate_proj", "mlp.up_proj"]),
            (b.mlp.down_proj, ["mlp.down_proj"]),
        ]:
            t = torch.cat([saved[n + ".weight"] for n in names])
            assert m.weight.shape == t.shape and torch.isfinite(t).all()
            m.weight.copy_(t)
            m.register_forward_pre_hook(hook)
            count += 1
    assert count == 256
    return count


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arrow", type=Path, help="Local Pile-10k training Arrow file")
    parser.add_argument("--awq", type=Path, help="Directory with dual 128 AWQ factors")
    args = parser.parse_args()
    run(args.model, args.arrow, args.output, args.awq)
