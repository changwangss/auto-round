# AWQ and dual-scale MXFP4 on Qwen3-32B

[Plan](README.md) · [中文](AWQ_CN.md) · [Baseline protocol](W4A4.md)

With AWQ, dual 512 averaged 82.73%, a difference of +1.08 percentage points versus standard MXFP4 and -0.65 points versus dual 128.

| Format | HellaSwag | PIQA | MMLU | GSM8K | Mean |
|---|---:|---:|---:|---:|---:|
| BF16 | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% |
| MXFP4 | 80.39% | 79.92% | 76.55% | 90.22% | 81.77% |
| Dual MXFP4 128 | 81.16% | 80.03% | 78.54% | 91.36% | 82.77% |
| Dual MXFP4 512 | 81.21% | 80.47% | 78.41% | 91.51% | 82.90% |
| MXFP4 + AWQ | 81.02% | 80.52% | 77.96% | 87.11% | 81.65% |
| Dual MXFP4 128 + AWQ | 81.64% | 80.90% | 79.18% | 91.81% | 83.38% |
| Dual MXFP4 512 + AWQ | 81.33% | 80.20% | 78.27% | 91.13% | 82.73% |

| Change (pp) | HellaSwag | PIQA | MMLU | GSM8K | Mean |
|---|---:|---:|---:|---:|---:|
| AWQ effect on standard | +0.63 | +0.60 | +1.41 | -3.11 | -0.12 |
| AWQ effect on dual 128 | +0.48 | +0.87 | +0.63 | +0.45 | +0.61 |
| Dual 128 minus standard with AWQ | +0.62 | +0.38 | +1.22 | +4.70 | +1.73 |
| AWQ effect on dual 512 | +0.12 | -0.27 | -0.14 | -0.38 | -0.17 |
| Dual 512 minus standard with AWQ | +0.31 | -0.33 | +0.31 | +4.02 | +1.08 |
| Dual 512 minus dual 128 with AWQ | -0.31 | -0.71 | -0.90 | -0.68 | -0.65 |

[Counts and raw accuracy](qwen32_awq_tasks.csv) · [Paired differences](qwen32_awq_pairs.csv) · [Calibration loss](qwen32_awq_scales.csv)

Dual 512 uses 75% fewer outer FP32 scales than dual 128. With AWQ, the 95% paired bootstrap interval for the mean difference (512 minus 128) was [-1.18, -0.11] percentage points. We resampled paired items within each task 50,000 times with seed 42. This captures item sampling uncertainty only. Calibration set and run variability remain unmeasured.

## Answer formatting on GSM8K

Dual 512 + AWQ gained 53 net correct answers over standard + AWQ (+4.02 points). Of these, 23 came from questions where both outputs matched the strict pattern and 30 from questions where only one matched. The other three tasks averaged a gain of just 0.10 points. Flexible extraction reversed the ranking of the two dual AWQ runs, with 89.92% for 512 and 88.70% for 128. [Format comparison for 512](qwen32_awq_extraction512.csv)

With AWQ, dual 128 led by 4.70 percentage points on strict match. AWQ lowered the standard score by 3.11 points and raised the dual score by 0.45 points. Most of the widening came from the standard regression. Flexible extraction gave 88.70% for dual and 86.88% for standard, a gap of 1.82 points. The dual score without AWQ was 90.14% under flexible extraction. These results do not establish an improvement in mathematical reasoning from AWQ.

On 1,223 questions where both outputs contained a strict-format answer, dual gained 35 net correct answers. On 88 questions where only one output contained a strict-format answer, dual gained 27 more. Neither output matched the pattern on the remaining eight questions. This post hoc comparison cannot determine whether reformatting would have fixed an error. [Output statistics](qwen32_awq_gsm.csv) · [Format comparison](qwen32_awq_extraction.csv)

## Evaluation and calibration

The Qwen3-32B W4A4 comparisons change weights and activations together, without HMT. The model, tasks and runs without AWQ come from the baseline experiment. HellaSwag and PIQA use length-normalized accuracy, MMLU weights subjects by item count and GSM8K uses strict match. The mean gives each task equal weight. Prompt and target hashes match by item. Differences use unrounded scores. Matrix multiplication uses BF16 after dequantization. Native hardware performance was not measured.

The [AWQ adaptation](qwen_awq.py) uses AutoRound's channel scaling formula and 20 candidates, including identity. Each format is calibrated independently without clipping. We shuffle [Pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k) training documents with seed 42 and take the first 512 tokens of the first 128 sufficiently long examples. All 65,536 positions contribute to mean absolute channel values. Every 32nd token contributes to the loss, giving 2,048 positions.

Each decoder layer has three independent scale searches covering Q/K/V, gate/up and down. Each candidate divides inputs and multiplies weights by the same per-channel factors. After W4A4 quantization of both sides, the objective is linear projection output MSE against BF16. The selected factors fold into the adjacent RMSNorm or up projection. Grouped-query attention has incompatible V and output projection widths, so the output projection remains W4A4 without V-to-output scaling. The local objective excludes error propagation across layers and any subsequent folding effects.

For dual 512, AWQ lowered calibration MSE in 190 of 192 projection groups with a median reduction of 9.92%. The mean accuracy change was −0.17 points with a paired bootstrap 95% interval of [−0.71, +0.38]. We found no clear gain from AWQ at this granularity.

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
python "$dir/qwen_awq.py" "$QWEN32" g512 --folder awq32
python "$dir/qwen_tasks.py" "$QWEN32" dual_dual --outer-group 512 --awq awq32 --output qwen32-results
```
