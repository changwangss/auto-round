"""Compare independent 50/200-step decays on four blocks and a held-out calibration prompt."""

import copy
import json
import sys
from pathlib import Path

import early
import torch
from diffusers import WanPipeline


@torch.no_grad()
def main(path, out):
    pipe = WanPipeline.from_pretrained(path, torch_dtype=torch.bfloat16, transformer_2=None).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.requires_grad_(False)
    prompts = early.PROMPTS + ["A sailboat glides across a mountain lake, clouds moving overhead."]
    cache = early.collect(pipe, "E", prompts)
    records = []
    for index, block in enumerate(pipe.transformer.blocks):
        target = [block(*args) for args in cache]
        if index in (0, 19, 22, 39):

            def evaluate(model):
                return (
                    torch.stack(
                        [
                            (model(*args).float() - y.float()).square().mean() / y.float().square().mean()
                            for args, y in zip(cache[-13:], target[-13:])
                        ]
                    )
                    .mean()
                    .item()
                )

            for budget in (50, 200):
                checks = (0, 10, 25, 50) if budget == 50 else (0, 50, 100, 150, 200)
                student = copy.deepcopy(block)
                _, row = early.tune(student, cache[:-13], "E", index, checks)
                row.update(budget=budget, heldout=evaluate(student))
                records.append(row)
                print(row, flush=True)
                out.write_text(json.dumps(records, indent=2))
                del student
        cache = [(y, *args[1:]) for y, args in zip(target, cache)]


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
