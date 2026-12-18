# Qwen3-32B scale granularity and projection selection

[Evaluation plan](README.md) · [中文](GRANULARITY_CN.md)

**Dual 512 across all projections** scored 82.90% on average, 1.13 percentage points above standard MXFP4. Its outer scales use one quarter of the storage required by dual 128. The 0.13-point difference in mean accuracy does not establish an accuracy advantage over 128 from this single run.

Using dual 128 on down projections alone scored 82.58%, retaining 80.6% of the mean gain over standard from dual 128 throughout. With similar weight storage, dual 512 throughout scored 0.32 points higher. Its extra weight storage was 1.47% compared with 1.58% for down only. Prioritize throughput and accuracy testing at 512 if the hardware supports larger K groups. With fixed groups of 128, down projections are a candidate for selective support.

The GSM8K ranking depends on answer extraction. Down-only dual scored 91.89% on strict match, 22 net correct answers above standard. Flexible extraction gave 88.78%, one answer below standard. Compared with dual 128, dual 512 gained two strict matches but lost 23 flexible matches. [Output and extraction statistics](qwen32_scale_gsm.csv)

Per-tensor scaling averaged 81.93%, 0.16 points above standard. It gained 1.28 points on MMLU and lost 0.76 and 0.23 points on PIQA and GSM8K respectively.

| W4A4 setup | Extra weight storage | HellaSwag | PIQA | MMLU | GSM8K | Mean | vs. standard (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | — | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% | — |
| Standard MXFP4 | 0% | 80.39% | 79.92% | 76.55% | 90.22% | 81.77% | — |
| Dual 128 | 5.88% | 81.16% | 80.03% | 78.54% | 91.36% | 82.77% | +1.00 |
| Dual 256 | 2.94% | 81.20% | 79.76% | 78.73% | 91.13% | 82.70% | +0.93 |
| Dual 512 | 1.47% | 81.21% | 80.47% | 78.41% | 91.51% | 82.90% | +1.13 |
| Dual per tensor | <0.001% | 80.74% | 79.16% | 77.83% | 89.99% | 81.93% | +0.16 |
| Dual 128 on down only | 1.58% | 80.83% | 79.98% | 77.62% | 91.89% | 82.58% | +0.81 |

[Counts](qwen32_scale_tasks.csv) · [Paired differences](qwen32_scale_pairs.csv) · [Alternative scoring](qwen32_scale_extra.csv)

## Evaluation design

We reuse the model, data and settings from the [four Qwen3-32B tasks](W4A4.md#qwen3-32b-task-accuracy). All quantized runs change weights and activations together without calibration or HMT. Standard MXFP4 uses an E8M0 scale for 32 values. Dual scale adds an FP32 outer scale. HellaSwag and PIQA use length-normalized accuracy, MMLU weights subjects by item count and GSM8K uses strict match. The mean gives each task equal weight. Differences use unrounded values. We checked matching prompts and targets for every item.

- **K groups**. Each weight row and each activation token use one outer scale per 128, 256 or 512 input values. For weights, the candidate with the smallest sum of squared errors wins among absmax / 6 and eight log-spaced scales. Activations use dynamic absmax / 6.
- **Per tensor**. One outer scale covers the full weight matrix of each vLLM linear operator. Q/K/V and gate/up each use a fused matrix. We sum candidate errors over all tiles before selecting a single scale for the matrix. Activation scaling covers the entire input tensor of each invocation. Requests in a batch share that scale, so batching can affect the results.
- **Down only**. All 64 FFN down projections use dual 128. Q/K/V, attention output, gate and up projections retain standard MXFP4. Everything else stays fixed.

## Storage assumptions

We count only quantized linear projections in the 64 decoder layers. Standard MXFP4 costs 4.25 bits per value. Applying dual scales everywhere adds 32/K bits per value for groups of K inputs, or 32 bits per tensor. Down projections account for 25,600/95,232 (26.88%) of projection weights, so dual 128 on down projections alone adds 0.0672 bits per weight on average. These projections also account for 25,600/44,032 (58.14%) of activation elements per token when counting fused operator inputs. Weight storage does not capture activation cost.

This is a BF16 simulation after dequantization. Storage estimates exclude alignment, padding, unquantized layers and runtime overhead. Native throughput and latency were not measured.

## Reproduction

Use the baseline environment and set QWEN32 to the same local BF16 snapshot. Run [qwen_tasks.py](qwen_tasks.py) from the repository root.

```bash
export PYTHONPATH="$PWD"
script=examples/dual_scale/qwen_tasks.py
python "$script" "$QWEN32" bf16_bf16
python "$script" "$QWEN32" mx_mx
for group in 128 256 512 tensor; do
    python "$script" "$QWEN32" dual_dual --outer-group "$group"
done
python "$script" "$QWEN32" dual_dual --outer-group 128 --down-only
```
