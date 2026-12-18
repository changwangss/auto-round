# Dual-scale MXFP4 accuracy on Wan2.2 and Qwen3

[中文](README_CN.md) · [W4A16](W4A16.md) · [W4A4](W4A4.md) · [AutoRound calibration](EARLY.md)

## Qwen3-32B W4A4 accuracy target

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

[Calibration, paired scores and reproduction](TUNING.md)

## Qwen3-32B with dual scales on both weights and activations

Both runs use 4-bit weights and activations. Standard MXFP4 uses one E8M0 scale per 32 values. Dual-scale MXFP4 adds one FP32 scale per 128 values on both sides. Neither run uses calibration or HMT.

| Metric | BF16 | Standard MXFP4 W4A4 | Dual-scale MXFP4 W4A4 | Dual vs. standard | Dual vs. BF16 |
|---|---:|---:|---:|---:|---:|
| HellaSwag acc_norm ↑ | 82.63% | 80.39% | 81.16% | +0.77 pp | -1.47 pp |
| PIQA acc_norm ↑ | 81.99% | 79.92% | 80.03% | +0.11 pp | -1.96 pp |
| MMLU acc ↑ | 80.77% | 76.55% | 78.54% | +1.99 pp | -2.23 pp |
| GSM8K strict ↑ | 92.87% | 90.22% | 91.36% | +1.14 pp | -1.52 pp |
| Equal-weight mean of four accuracies | 84.57% | 81.77% | 82.77% | +1.00 pp | −1.79 pp |

MMLU gained 280 net correct answers, the largest improvement. PIQA gained only two. Differences use unrounded scores. The runs simulate quantization with BF16 computation.

[Paired counts](qwen32_tasks.csv) · [Protocol and other comparisons](W4A4.md#qwen3-32b-task-accuracy)

### Qwen3-32B with AWQ

| Format | HellaSwag | PIQA | MMLU | GSM8K | Mean |
|---|---:|---:|---:|---:|---:|
| BF16 | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% |
| MXFP4 + AWQ | 81.02% | 80.52% | 77.96% | 87.11% | 81.65% |
| Dual MXFP4 128 + AWQ | 81.64% | 80.90% | 79.18% | 91.81% | 83.38% |
| Dual MXFP4 512 + AWQ | 81.33% | 80.20% | 78.27% | 91.13% | 82.73% |

With AWQ, dual 512 averaged 82.73%, a difference of +1.08 percentage points versus standard MXFP4 and -0.65 points versus dual 128. [Results and reproduction](AWQ.md)

## 1. Online quantization

| Comparison | Status | Key result |
|---|---|---|
| W4A16 · standard vs. dual weights | Complete for both models | Wan2.2 weight NMSE fell by about 19%. Qwen3 perplexity changed from 10.199 to 10.244. |
| W4A4 · standard vs. dual on each side | Complete for both models | Dual weights and activations improved Qwen3-32B accuracy by 1.00 percentage point on average across four tasks. For Wan2.2, dual activations lowered PSNR in all four matched comparisons at seed 42. |

These calibration-free tests use weight MSE search at load time and dynamic activation scales at inference. All linear operations use BF16 after dequantization. [Weight errors and denoising trajectories](W4A16.md) · [Four W4A4 combinations and videos](W4A4.md)

## 2. Offline quantization

| Comparison | Status | Findings and open questions |
|---|---|---|
| MXFP4 + AWQ vs. dual + AWQ | [W4A4 complete](AWQ.md) | Qwen3-32B results cover standard MXFP4, dual 128 and dual 512. |
| Dual 128 with AutoRound, AWQ + AutoRound or selective HMT | [W4A4 complete](TUNING.md) | All Qwen3-32B decoder projections remain W4A4. |
| MXFP4 + AutoRound vs. dual + AutoRound | Partial | [Wan2.2 dual W4A16 calibration](EARLY.md) improved mean PSNR over three seeds. A matched W4A4 comparison is pending. |
| MXFP4 + SmoothQuant vs. dual + SmoothQuant | Planned | For W4A4, match the calibration data, smoothing policy and activation format. |
| MXFP4 + HMT vs. dual + HMT | [W4A4 complete](HMT.md) | Full HMT improved dual-scale PSNR on both Wan prompts and increased Qwen3 perplexity for both formats. See [garden first-frame alignment](HMT.md#garden-first-frame-alignment) for the signed HMT trials. |
| MXFP4 + SVDQuant vs. dual + SVDQuant | Planned | For W4A4, match the rank, low-rank branch precision and smoothing settings. |

HMT requires no calibration data. Only the weights can be rotated ahead of time. Activation rotation runs at inference. The matched AutoRound, SmoothQuant and SVDQuant comparisons remain open.

## 3. Scale granularity

**Dual 512 across all projections** scored 82.90% on average, 1.13 percentage points above standard MXFP4. Its outer scales use one quarter of the storage required by dual 128. The 0.13-point difference in mean accuracy does not establish an accuracy advantage over 128 from this single run.

| W4A4 setup | Extra weight storage | HellaSwag | PIQA | MMLU | GSM8K | Mean | vs. standard (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | — | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% | — |
| Standard MXFP4 | 0% | 80.39% | 79.92% | 76.55% | 90.22% | 81.77% | — |
| Dual 128 | 5.88% | 81.16% | 80.03% | 78.54% | 91.36% | 82.77% | +1.00 |
| Dual 256 | 2.94% | 81.20% | 79.76% | 78.73% | 91.13% | 82.70% | +0.93 |
| Dual 512 | 1.47% | 81.21% | 80.47% | 78.41% | 91.51% | 82.90% | +1.13 |
| Dual per tensor | <0.001% | 80.74% | 79.16% | 77.83% | 89.99% | 81.93% | +0.16 |
| Dual 128 on down only | 1.58% | 80.83% | 79.98% | 77.62% | 91.89% | 82.58% | +0.81 |

[Scores, storage estimates and reproduction](GRANULARITY.md) · [Wan2.2 single-projection error](W4A16.md) · [Measurements](results.csv)

## 4. Model validation

- **Wan2.2-T2V-A14B** · [W4A16 expert ablations](W4A16.md) and [W4A4 videos](W4A4.md) use two prompts and seed 42. PSNR measures agreement with a matched BF16 video. [Calibration](EARLY.md) also covers seeds 43 and 44.
- **Qwen3-8B** · [Nine weight and activation combinations](qwen_ppl.csv) on WikiText-2. Task accuracy and native FP4 performance remain unmeasured.
- **Qwen3-32B** · [Four downstream tasks](W4A4.md#qwen3-32b-task-accuracy)
