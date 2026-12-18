# Dual-scale MXFP4 accuracy on Wan2.2 and Qwen3

[中文](README_CN.md) · [W4A16](W4A16.md) · [W4A4](W4A4.md) · [AutoRound calibration](EARLY.md)

Does an extra FP32 scale improve accuracy enough to justify storing it? **The clearest gain so far is on Qwen3-8B activations.** With standard MXFP4 weights, changing only the activation scale reduced WikiText-2 perplexity from 10.995 to 10.477. Wan2.2 results depend on the scene.

## 1. Online quantization

| Comparison | Status | Key result |
|---|---|---|
| W4A16 · standard vs. dual weights | Complete for both models | Wan2.2 weight NMSE fell by about 19%. Qwen3 perplexity changed from 10.199 to 10.244. |
| W4A4 · standard vs. dual on each side | Complete for both models | The best Qwen3 combination kept standard weights and used dual activations. For Wan2.2, dual activations lowered PSNR in all four matched comparisons at seed 42. |

These calibration-free tests use weight MSE search at load time and dynamic activation scales at inference. All linear operations use BF16 after dequantization. [Weight errors and denoising trajectories](W4A16.md) · [Four W4A4 combinations and videos](W4A4.md)

## 2. Offline quantization

| Comparison | Status | Findings and open questions |
|---|---|---|
| MXFP4 + AutoRound vs. dual + AutoRound | Partial | [Wan2.2 dual W4A16 calibration](EARLY.md) improved mean PSNR over three seeds. A matched W4A4 comparison is pending. |
| MXFP4 + SmoothQuant vs. dual + SmoothQuant | Planned | For W4A4, match the calibration data, smoothing policy and activation format. |
| MXFP4 + HMT vs. dual + HMT | [W4A4 complete](HMT.md) | Full HMT improved dual-scale PSNR on both Wan prompts and increased Qwen3 perplexity for both formats. See [garden first-frame alignment](HMT.md#garden-first-frame-alignment) for the signed HMT trials. |
| MXFP4 + SVDQuant vs. dual + SVDQuant | Planned | For W4A4, match the rank, low-rank branch precision and smoothing settings. |

HMT requires no calibration data. Only the weights can be rotated ahead of time. Activation rotation runs at inference. The matched AutoRound, SmoothQuant and SVDQuant comparisons remain open.

## 3. Scale granularity

Each group of 32 values along K shares one E8M0 scale. The table varies the additional FP32 scale. Storage excludes alignment and padding.

| Outer scale | Bits per weight | [Single-projection NMSE](results.csv) ↓ | End-to-end coverage |
|---|---:|---:|---|
| None (standard MXFP4) | 4.25 | 0.011964 | Both models |
| Per tensor | 4.25 + 32/N | 0.011516 | Pending |
| Per 128 | 4.50 | 0.009765 | Both models |
| Per 256 | 4.375 | 0.010299 | Pending |
| Per 512 | 4.3125 | Pending | Pending |

N is the number of weights in the tensor. The [single-layer study](W4A16.md) covers the first high-noise self-attention query projection in Wan2.2. The best group size for deployment is still open.

## 4. Model validation

- **Wan2.2-T2V-A14B** · [W4A16 expert ablations](W4A16.md) and [W4A4 videos](W4A4.md) use two prompts and seed 42. PSNR measures agreement with a matched BF16 video. [Calibration](EARLY.md) also covers seeds 43 and 44.
- **Qwen3-8B** · [Nine weight and activation combinations](qwen_ppl.csv) on WikiText-2. Task accuracy and native FP4 performance remain unmeasured.
