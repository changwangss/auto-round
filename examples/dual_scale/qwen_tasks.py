"""Evaluate Qwen3 W4A4 with lm-eval and the vLLM eager runner on one GPU."""

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from w4a4 import activation, quantize


@triton.jit
def kernel(X, Y, DUAL: tl.constexpr):
    off = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    v = tl.reshape(tl.load(X + off).to(tl.float32), (8, 4, 32))
    a = tl.abs(v)
    peak = tl.max(a, 2) * (1.0 / 6.0)
    if DUAL:
        outer = tl.max(peak, 1)
        outer = tl.where(outer > 0, outer, 1.0)
        p = libdevice.div_rn(peak, outer[:, None] + tl.full((8, 4), 0.0, tl.float32))
    else:
        p = peak
    e = tl.maximum(-127.0, tl.minimum(127.0, tl.ceil(tl.log2(tl.where(p > 0, p, 1.0)))))
    s = tl.exp2(e)
    if DUAL:
        s = s * outer[:, None]
    x = libdevice.div_rn(a, s[:, :, None] + tl.full((8, 4, 32), 0.0, tl.float32))
    q = tl.where(
        x < 2.0,
        libdevice.rint(2.0 * x) * 0.5,
        tl.where(x < 4.0, libdevice.rint(x), tl.minimum(3.0, libdevice.rint(x * 0.5)) * 2.0),
    )
    y = tl.where(v < 0.0, -q, q) * s[:, :, None]
    tl.store(Y + off, tl.reshape(y, (1024,)))


def qdq(x, dual):
    assert x.shape[-1] % 128 == 0 and x.numel() % 1024 == 0 and x.dtype == torch.bfloat16, (x.shape, x.dtype)
    x = x.contiguous()
    y = torch.empty_like(x)
    kernel[(x.numel() // 1024,)](x, y, dual, num_warps=4)
    return y


def configure(model, weight, act):
    """Rotate no layers. QKV and gate/up share inputs and are fused in vLLM."""
    layers = [
        m for k, m in model.named_modules() if k.split(".")[-1] in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
    ]
    if len(layers) != 4 * len(model.model.layers):
        raise ValueError("Expected four fused projections per Qwen3 decoder layer")
    dual = act == "dual"
    for width in {m.weight.shape[-1] for m in layers}:
        if width % 1024:
            raise ValueError("This reference kernel requires widths divisible by 1024")
        x = torch.randn((128, width), device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(qdq(x, dual), activation(x, dual), rtol=0, atol=0)

    def hook(module, args):
        return (qdq(args[0], dual), *args[1:])

    with torch.inference_mode():
        for layer in layers:
            for chunk in layer.weight.split(1024):
                chunk.copy_(quantize(chunk, 128 if weight == "dual" else 0, 8).decode())
            layer.register_forward_pre_hook(hook)
    return len(layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("format", choices=("bf16_bf16", "mx_mx", "mx_dual", "dual_dual", "dual_mx"))
    parser.add_argument("--tasks", default="piqa,hellaswag,gsm8k,mmlu")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--awq", type=Path, help="Qwen3-32B scales produced by qwen_awq.py")
    args = parser.parse_args()
    if args.awq and args.format not in ("mx_mx", "dual_dual"):
        parser.error("AWQ requires mx_mx or dual_dual")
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
    if args.awq:
        from qwen_awq import fold

        print("AWQ blocks", lm.model.apply_model(lambda m: fold(m, args.awq, weight)))
    if weight != "bf16":
        print("Quantized projections", lm.model.apply_model(lambda m: configure(m, weight, act)))
    folder = args.output / (f"awq_{weight}" if args.awq else args.format)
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
