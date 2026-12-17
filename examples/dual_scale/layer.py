"""Measure the first Wan attention projection without loading either complete expert."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from auto_round.data_type.dual_scale import quantize


def benchmark(model):
    key = "blocks.0.attn1.to_q.weight"
    root = model / "transformer"
    index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())
    with safe_open(root / index["weight_map"][key], framework="pt", device="cpu") as shard:
        weight = shard.get_tensor(key).cuda().bfloat16()
    for group in [0, -1, 256, 128, 64]:
        for search in [0, 8]:
            packed = quantize(weight, group, search)
            error = (weight.float() - packed.decode().bfloat16().float()).norm() / weight.float().norm()
            print(group, search, error.square().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    benchmark(parser.parse_args().model)
