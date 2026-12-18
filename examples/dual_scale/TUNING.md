# The 1% accuracy target for dual-scale MXFP4 W4A4 on Qwen3-32B

[Plan](README.md) · [中文](TUNING_CN.md) · [Protocol](W4A4.md) · [AWQ calibration](AWQ.md)

Dual 128 + AWQ + AutoRound averaged **83.74%** against 84.57% for BF16. The absolute loss was 0.83 percentage points and the relative loss was 0.979%. Both targets were met on the mean. MMLU still lost 1.84% relative to BF16.

| Method | HellaSwag | PIQA | MMLU | GSM8K | Mean | Loss (pp) | Relative loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% | 0.00 | 0.000% |
| MXFP4 | 80.39% | 79.92% | 76.55% | 90.22% | 81.77% | 2.80 | 3.306% |
| Dual 128 | 81.16% | 80.03% | 78.54% | 91.36% | 82.77% | 1.79 | 2.122% |
| MXFP4 + AWQ | 81.02% | 80.52% | 77.96% | 87.11% | 81.65% | 2.91 | 3.446% |
| Dual 128 + AWQ | 81.64% | 80.90% | 79.18% | 91.81% | 83.38% | 1.19 | 1.401% |
| Dual 128 + AutoRound | 81.15% | 80.63% | 79.13% | 91.66% | 83.14% | 1.42 | 1.684% |
| Dual 128 + AWQ + AutoRound | 81.88% | 81.23% | 79.28% | 92.57% | 83.74% | 0.83 | 0.979% |
| Dual 128 + Selective HMT | 81.26% | 79.65% | 79.24% | 93.25% | 83.35% | 1.22 | 1.438% |

Relative loss is one minus the ratio of the quantized mean to the BF16 mean. We use acc_norm on HellaSwag and PIQA, item-weighted accuracy on MMLU and strict match on GSM8K. The four tasks have equal weight. Differences use unrounded scores. Document, prompt and target hashes matched across all 27,241 items. [Counts and scores](qwen32_tune_tasks.csv) · [Paired results](qwen32_tune_pairs.csv)

## Findings

- AutoRound alone changed the dual 128 mean by +0.37 percentage points. Adding AutoRound after AWQ raised the AWQ mean by 0.36 points. The net gains were 24, 6, 15 and 10 correct answers in table order. A matched standard MXFP4 + AutoRound run is missing, so these results cannot isolate the contribution of the dual format to the combined score.
- Dual 128 + AWQ + AutoRound lost 0.916%, 0.929%, 1.843% and 0.327% relative to BF16. The net deficits were 76, 14, 209 and 4 correct answers respectively.
- Selective HMT gained 0.58 points over unrotated dual 128. On GSM8K it scored 0.38 points above BF16 with strict match and 0.53 points below with flexible extraction. PIQA fell 0.38 points versus unrotated dual 128.

## Sensitivity to scoring

The relative target requires a mean of 83.7217%. The combined score of 83.7399% cleared it by 0.0181 points. One fewer correct answer on GSM8K would reverse that decision. Averaging the four individual relative losses gives 1.004%. With flexible GSM8K extraction the combined mean is 83.40% versus 84.42% for BF16, a relative loss of 1.205%. [GSM8K statistics](qwen32_tune_gsm.csv)

Resampling paired items within tasks 50,000 times with seed 42 gave a 95% bootstrap interval of [0.37, 1.29] percentage points for the absolute loss against BF16. This reflects item sampling only. A single run does not establish consistent compliance with the target.

## Methods

All 448 linear projections across 64 decoder blocks use W4A4, including unrotated projections. For both weights and activations the dual format shares one FP32 scale per 128 consecutive K values and one E8M0 scale per 32 values. Embeddings, normalization and the output head retain baseline precision. BF16 matrix multiplication follows dequantization. Hardware performance was not measured.

The [AutoRound adaptation](qwen_round.py) uses AutoRound SignSGD and block output MSE. Each block receives inputs and targets from the original BF16 model. We freeze both scales and learn rounding offsets in E2M1 index space with a straight-through estimator for dynamic activation quantization. The 128 Pile-10k sequences of 512 tokens each match the AWQ run. Each update samples four of the first 112 sequences. The initial learning rate of 0.01 decays linearly over 40 steps. Every ten steps we evaluate the last 16 sequences and retain the best checkpoint including step zero. The earlier AWQ search used all 128 sequences. Median block MSE fell 7.16% without AWQ and 5.52% with AWQ. [Block losses](qwen32_tune_blocks.csv)

[Selective HMT](qwen_tasks.py) reuses 2,048 positions from AWQ collection. We apply a normalized 128-point Hadamard transform to both inputs and weights only when this reduces projection output MSE against BF16. Selection retained 64 QKV, 53 gate/up and 54 down projections. Inputs to o_proj were unavailable so those projections kept the original W4A4 format. [Selection results](qwen32_tune_hmt.csv)

## Reproduction

Use the baseline environment and set QWEN32 to the local BF16 model. Skip the first two Python commands if the same calibration samples and dual 128 AWQ factors already exist. Each tuning run saves about 63 GB of dequantized BF16 weights.

```bash
export PYTHONPATH="$PWD"
dir=examples/dual_scale
python "$dir/qwen_awq.py" "$QWEN32" collect --folder awq32
python "$dir/qwen_awq.py" "$QWEN32" dual --folder awq32
python "$dir/qwen_round.py" "$QWEN32" ar128
python "$dir/qwen_round.py" "$QWEN32" awq_ar128 --awq awq32
for run in ar128 awq_ar128; do
    python "$dir/qwen_tasks.py" "$QWEN32" dual_dual --rounded "$run"
done
python "$dir/qwen_tasks.py" "$QWEN32" dual_dual --selective-hmt awq32
```
