# AWQ and dual-scale MXFP4 on Qwen3-32B

[Plan](README.md) · [中文](AWQ_CN.md) · [Baseline protocol](W4A4.md)

With AWQ on both sides of the comparison, dual-scale W4A4 led standard W4A4 by 1.73 percentage points on average. AWQ changed the dual-scale mean by +0.61 points and the standard mean by −0.12 points.

| Format | HellaSwag | PIQA | MMLU | GSM8K | Mean |
|---|---:|---:|---:|---:|---:|
| BF16 | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% |
| MXFP4 | 80.39% | 79.92% | 76.55% | 90.22% | 81.77% |
| Dual MXFP4 | 81.16% | 80.03% | 78.54% | 91.36% | 82.77% |
| MXFP4 + AWQ | 81.02% | 80.52% | 77.96% | 87.11% | 81.65% |
| Dual MXFP4 + AWQ | 81.64% | 80.90% | 79.18% | 91.81% | 83.38% |

| Change (pp) | HellaSwag | PIQA | MMLU | GSM8K | Mean |
|---|---:|---:|---:|---:|---:|
| AWQ effect on standard | +0.63 | +0.60 | +1.41 | -3.11 | -0.12 |
| AWQ effect on dual | +0.48 | +0.87 | +0.63 | +0.45 | +0.61 |
| Dual minus standard with AWQ | +0.62 | +0.38 | +1.22 | +4.70 | +1.73 |

[Counts and raw accuracy](qwen32_awq_tasks.csv) · [Paired differences](qwen32_awq_pairs.csv) · [Calibration loss](qwen32_awq_scales.csv)

## Why is the GSM8K gap larger?

With AWQ, dual-scale W4A4 led by 4.70 percentage points on strict match. AWQ lowered the standard score by 3.11 points and raised the dual score by 0.45 points. Most of the widening came from the standard regression. Flexible extraction gave 88.70% for dual and 86.88% for standard, a gap of 1.82 points. The dual score without AWQ was 90.14% under flexible extraction. These results do not establish an improvement in mathematical reasoning from AWQ.

On 1,223 questions where both outputs contained a strict-format answer, dual gained 35 net correct answers. On 88 questions where only one output contained a strict-format answer, dual gained 27 more. Neither output matched the pattern on the remaining eight questions. This post hoc comparison cannot determine whether reformatting would have fixed an error. [Output statistics](qwen32_awq_gsm.csv) · [Format comparison](qwen32_awq_extraction.csv)

## Evaluation and calibration

The Qwen3-32B W4A4 comparisons change weights and activations together, without HMT. The model, tasks and runs without AWQ come from the baseline experiment. HellaSwag and PIQA use length-normalized accuracy, MMLU weights subjects by item count and GSM8K uses strict match. The mean gives each task equal weight. Prompt and target hashes match by item. Differences use unrounded scores. Matrix multiplication uses BF16 after dequantization. Native hardware performance was not measured.

The [AWQ adaptation](qwen_awq.py) uses AutoRound's channel scaling formula and 20 candidates, including identity. Each format is calibrated independently without clipping. We shuffle [Pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k) training documents with seed 42 and take the first 512 tokens of the first 128 sufficiently long examples. All 65,536 positions contribute to mean absolute channel values. Every 32nd token contributes to the loss, giving 2,048 positions.

Each decoder layer has three independent scale searches covering Q/K/V, gate/up and down. Each candidate divides inputs and multiplies weights by the same per-channel factors. After W4A4 quantization of both sides, the objective is linear projection output MSE against BF16. The selected factors fold into the adjacent RMSNorm or up projection. Grouped-query attention has incompatible V and output projection widths, so the output projection remains W4A4 without V-to-output scaling. The local objective excludes error propagation across layers and any subsequent folding effects.

## Reproduction

Use the [baseline environment](W4A4.md) and set QWEN32 to the local BF16 model directory. Collect activations once. Search and evaluate each format in its own process. Use a fresh calibration directory when changing models or datasets.

```bash
export PYTHONPATH="$PWD"
dir=examples/dual_scale
python "$dir/qwen_awq.py" "$QWEN32" collect --folder awq32
for fmt in mx dual; do
    python "$dir/qwen_awq.py" "$QWEN32" "$fmt" --folder awq32
    python "$dir/qwen_tasks.py" "$QWEN32" "${fmt}_${fmt}" --awq awq32 --output qwen32-results
done
```
