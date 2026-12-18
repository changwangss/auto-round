"""Evaluate Qwen3 W4A4 with lm-eval and the vLLM eager runner on one GPU."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from w4a4 import quantize

from auto_round.data_type.dual_scale import _round


@triton.jit
def kernel(X, Y, GLOBAL, GROUP: tl.constexpr):
    off = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    G: tl.constexpr = GROUP if GROUP > 0 else 128
    v = tl.reshape(tl.load(X + off).to(tl.float32), (1024 // G, G // 32, 32))
    a = tl.abs(v)
    peak = tl.max(a, 2) * (1.0 / 6.0)
    if GROUP == -1:
        shared = tl.load(GLOBAL)
        p = libdevice.div_rn(peak, shared + tl.full((1024 // G, G // 32), 0.0, tl.float32))
    elif GROUP > 0:
        outer = tl.max(peak, 1)
        outer = tl.where(outer > 0, outer, 1.0)
        p = libdevice.div_rn(peak, outer[:, None] + tl.full((1024 // G, G // 32), 0.0, tl.float32))
    else:
        p = peak
    e = tl.maximum(-127.0, tl.minimum(127.0, tl.ceil(tl.log2(tl.where(p > 0, p, 1.0)))))
    s = tl.exp2(e)
    if GROUP == -1:
        s = s * shared
    elif GROUP > 0:
        s = s * outer[:, None]
    x = libdevice.div_rn(a, s[:, :, None] + tl.full((1024 // G, G // 32, 32), 0.0, tl.float32))
    q = tl.where(
        x < 2.0,
        libdevice.rint(2.0 * x) * 0.5,
        tl.where(x < 4.0, libdevice.rint(x), tl.minimum(3.0, libdevice.rint(x * 0.5)) * 2.0),
    )
    y = tl.where(v < 0.0, -q, q) * s[:, :, None]
    tl.store(Y + off, tl.reshape(y, (1024,)))


def qdq(x, group):
    assert x.shape[-1] % max(group, 32) == 0 and x.numel() % 1024 == 0 and x.dtype == torch.bfloat16, (x.shape, x.dtype)
    x = x.contiguous()
    y = torch.empty_like(x)
    if group == -1:
        peak = x.abs().amax().float() / 6
        shared = torch.where(peak > 0, peak, 1.0)
    else:
        shared = x
    kernel[(x.numel() // 1024,)](x, y, shared, group, num_warps=4)
    return y


def fixed_outer(rows, s):
    x = rows.float().reshape(-1, 32)
    a = x.abs()
    exponent = (a.amax(1, keepdim=True) / 6 / s).log2().ceil().clamp(-127, 127)
    scale = s * torch.exp2(exponent)
    z = a / scale
    lo = _round(z * 2) * (scale * 0.5)
    hi = _round(z) * scale
    le = (a - lo).square().sum(-1, keepdim=True)
    he = (a - hi).square().sum(-1, keepdim=True)
    use = (le < he) & (exponent > -127)
    return torch.where(use, lo, hi).copysign_(x).reshape_as(rows), torch.where(use, le, he).sum()


@torch.no_grad()
def tensor_qdq(weight, chunk=1024):
    """Fit one FP32 scale over the whole matrix even when it is processed in tiles."""
    peak = weight.abs().amax().float() / 6
    initial = torch.where(peak > 0, peak, 1.0)
    candidates = torch.cat((initial.view(1), initial.new_tensor([2 ** (i / 8) for i in range(8)])))
    costs = []
    for s in candidates.unbind():
        costs.append(torch.stack([fixed_outer(rows, s)[1] for rows in weight.split(chunk)]).sum())
    best = candidates[torch.stack(costs).argmin()]
    for rows in weight.split(chunk):
        rows.copy_(fixed_outer(rows, best)[0])
    return best


def projection_groups(name, weight, act, group, down_only):
    """Return weight and activation K groups for a fused vLLM projection."""
    if down_only and not name.endswith("down_proj"):
        return 0, 0
    return group if weight == "dual" else 0, group if act == "dual" else 0


def configure(model, weight, act, group=128, down_only=False):
    """Apply per-projection W4A4 simulation before the first task."""
    names = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    groups = {
        m: projection_groups(k, weight, act, group, down_only)
        for k, m in model.named_modules()
        if k.split(".")[-1] in names
    }
    blocks = len(model.model.layers)
    if len(groups) != 4 * blocks:
        raise ValueError("Expected four fused projections per Qwen3 decoder layer")
    if down_only and sum(v != (0, 0) for v in groups.values()) != blocks:
        raise ValueError("Expected exactly one dual down projection per block")
    for width, g in {(m.weight.shape[-1], ag) for m, (_, ag) in groups.items()}:
        if width % 1024:
            raise ValueError("The activation kernel requires widths divisible by 1024")
        x = torch.randn((128, width), device="cuda", dtype=torch.bfloat16)
        x[0] = 0
        x[1, ::32] = 6
        x[2, :32] = 0
        torch.testing.assert_close(qdq(x, g), quantize(x, g, 0).decode().to(x.dtype), rtol=0, atol=0)

    def hook(module, args):
        return (qdq(args[0], groups[module][1]), *args[1:])

    with torch.inference_mode():
        for layer, (wg, _) in groups.items():
            if wg == -1:
                tensor_qdq(layer.weight)
            else:
                for chunk in layer.weight.split(1024):
                    chunk.copy_(quantize(chunk, wg, 8).decode())
            layer.register_forward_pre_hook(hook)
    return len(groups)


@torch.no_grad()
def selective(model, folder, report):
    h = torch.ones(1, 1, device="cuda")
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    h = h / (128**0.5)

    def rotate(x):
        return (x.reshape(-1, 128).float() @ h).reshape_as(x).to(x.dtype)

    def encode(w):
        return torch.cat([quantize(t, 128, 8).decode().to(t.dtype) for t in w.split(1024)])

    selected = set()

    def hook(m, args):
        x = rotate(args[0]) if m in selected else args[0]
        return (qdq(x, 128), *args[1:])

    rows = []
    for i, b in enumerate(model.model.layers):
        for k, m in [
            ("qkv", b.self_attn.qkv_proj),
            ("o", b.self_attn.o_proj),
            ("gate_up", b.mlp.gate_up_proj),
            ("down", b.mlp.down_proj),
        ]:
            w = m.weight
            best = encode(w)
            if k != "o":
                _, x = torch.load(Path(folder) / f"{i}_{k}.pt", map_location="cuda", weights_only=True)
                y = (x @ w.T).float()
                rotated = encode(rotate(w))

                def loss(a, b, y=y):
                    return ((qdq(a, 128) @ b.T).float() - y).square().mean().item()

                before, after = loss(x, best), loss(rotate(x), rotated)
                if after < before:
                    selected.add(m)
                    best = rotated
                rows.append(dict(block=i, projection=k, original=before, rotated=after, selected=after < before))
            w.copy_(best)
            m.register_forward_pre_hook(hook)
        if i % 8 == 7:
            print("HMT", i, len(selected), flush=True)
    assert len(rows) == 192
    Path(report).write_text(json.dumps(rows))
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("format", choices=("bf16_bf16", "mx_mx", "mx_dual", "dual_dual", "dual_mx"))
    parser.add_argument("--tasks", default="piqa,hellaswag,gsm8k,mmlu")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--awq", type=Path, help="Qwen3-32B scales produced by qwen_awq.py")
    parser.add_argument(
        "--outer-group",
        choices=("128", "256", "512", "tensor"),
        default="128",
        help="FP32 scale granularity for dual weights and activations",
    )
    parser.add_argument("--down-only", action="store_true", help="Use dual scales only for FFN down projections")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--selective-hmt", type=Path, help="Calibration directory from qwen_awq.py collect")
    variant.add_argument("--rounded", type=Path, help="Directory of tuned blocks produced by qwen_round.py")
    args = parser.parse_args()
    if (args.selective_hmt or args.rounded) and (
        args.format != "dual_dual" or args.outer_group != "128" or args.down_only or args.awq
    ):
        parser.error("Selective HMT and tuned blocks require dual_dual 128. Apply AWQ during tuning.")
    group = -1 if args.outer_group == "tensor" else int(args.outer_group)
    if (group != 128 or args.down_only) and args.format != "dual_dual":
        parser.error("Granularity and selective runs require dual_dual")
    if args.awq and args.format not in ("mx_mx", "dual_dual"):
        parser.error("AWQ requires mx_mx or dual_dual")
    if args.awq and (args.down_only or group not in (128, 512)):
        parser.error("Dual AWQ supports all projections with groups of 128 or 512")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    import lm_eval
    from lm_eval.models.vllm_causallms import VLLM

    lm = VLLM(
        pretrained=args.model,
        tensor_parallel_size=1,
        max_model_len=8192,
        max_num_batched_tokens=32768,
        max_num_seqs=128,
        add_bos_token=True,
        gpu_memory_utilization=0.90,
        dtype="bfloat16",
        max_gen_toks=2048,
        enable_prefix_caching=False,
        kv_cache_dtype="auto",
        batch_size="auto",
        enforce_eager=True,
        attention_backend="FLASH_ATTN",
    )
    weight, act = args.format.split("_")
    if args.selective_hmt:
        folder = args.output / "selective128"
        folder.mkdir(parents=True, exist_ok=True)
        print(
            "Rotated projections",
            lm.model.apply_model(lambda m: selective(m, args.selective_hmt, folder / "selection.json")),
        )
    elif args.rounded:
        from qwen_round import install

        method = (args.rounded / "method.txt").read_text().strip()
        if method not in ("ar128", "awq_ar128"):
            parser.error("Unknown rounding method")
        folder = args.output / method
        print("Tuned projections", lm.model.apply_model(lambda m: install(m, args.rounded)))
    else:
        if args.awq:
            from qwen_awq import fold

            scale_format = "g512" if group == 512 else weight
            print("AWQ blocks", lm.model.apply_model(lambda m: fold(m, args.awq, scale_format)))
        if weight != "bf16":
            print(
                "Quantized projections",
                lm.model.apply_model(lambda m: configure(m, weight, act, group, args.down_only)),
            )
        if args.awq:
            folder = args.output / f"awq_{scale_format}"
        elif group != 128 or args.down_only:
            folder = args.output / (("down" if args.down_only else "g") + args.outer_group)
        else:
            folder = args.output / args.format
    folder.mkdir(parents=True, exist_ok=True)
    for task in args.tasks.split(","):
        result = lm_eval.simple_evaluate(
            model=lm,
            tasks=[task],
            random_seed=42,
            numpy_random_seed=42,
            torch_random_seed=42,
            fewshot_random_seed=42,
            bootstrap_iters=0,
            log_samples=True,
        )
        output = folder / (task + ".json")
        output.write_text(json.dumps(result, default=str))
        print(task, result["results"].get(task, result.get("groups", {}).get(task)))


if __name__ == "__main__":
    main()
