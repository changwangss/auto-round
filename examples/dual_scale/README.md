# Wan2.2 T2V · Dual-scale MXFP4 experiment

[中文报告](README_CN.md) · [Results](ablation.csv) · [Step metrics](steps.csv) · [Block metrics](blocks.csv)

## 1. What we tested

### First, measure weight reconstruction error

We started with the [first attention query projection](results.csv) in [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers).
MXFP4 shares one E8M0 scale per 32 E2M1 weights. Dual 128 adds one FP32 scale per 128 weights along K.
Both methods search the E8M0 exponents.

The single-layer improvement led us to check [all 400 Linear layers in each expert](wan_results.csv).
Weight NMSE divides the sum of squared reconstruction errors by the sum of squared original BF16 weights. Lower is better.

| Scope | MXFP4 NMSE | Dual 128 NMSE | Relative reduction |
|---|---:|---:|---:|
| High-noise block 0 · `attn1.to_q` | 0.011964 | 0.009765 | **18.4%** |
| High-noise expert · 400 layers | 0.012449 | 0.010103 | **18.9%** |
| Low-noise expert · 400 layers | 0.012245 | 0.009945 | **18.8%** |

### Then, compare generated videos

**With weight error down about 19% in both experts, would the videos also match BF16 more closely?**
We tested BF16, MXFP4 and Dual 128 on the garden cat, then repeated the comparison on the boxing cats.
Each case used identical initial noise and text embeddings across runs, with BF16 compute on B200.

[![Garden cat · BF16, MXFP4 and Dual Scale 128 from left to right](media/garden-three.webp)](media/garden-three.mp4)

**Garden cat · BF16, MXFP4 and Dual Scale 128 from left to right** · [Watch MP4 · 16 fps](media/garden-three.mp4)

| Case | Resolution | Frames | High / low noise steps |
|---|---|---:|---:|
| Garden cat | 832 × 480 | 33 | 10 / 20 |
| Boxing cats · model card example | 1280 × 720 | 81 | 13 / 27 |

Both used seed 42, guidance 4/3 and 16 fps. PSNR measures pixel agreement with each case's BF16 video before encoding. Higher is closer.

## 2. Results

| Run | High noise | Low noise | Garden PSNR (dB) | Boxing PSNR (dB) |
|---|---|---|---:|---:|
| A | BF16 | BF16 | Reference | Reference |
| B | MXFP4 | MXFP4 | 15.62 | 10.78 |
| C | Dual | Dual | 13.39 | 11.16 |
| **D** | **BF16** | **Dual** | **26.33** | **24.68** |
| E | Dual | BF16 | 13.27 | 11.15 |
| F | MXFP4 | Dual | 15.59 | 10.81 |

### Garden cat · [Watch MP4](media/garden.mp4)

[![Garden cat in six runs, A–C above D–F](media/garden.webp)](media/garden.mp4)

### Boxing cats · [Watch MP4](media/boxing.mp4)

[![Boxing cats in six runs, A–C above D–F](media/boxing.webp)](media/boxing.mp4)

## 3. Why did lower weight error sometimes give lower PSNR?

Switching from MXFP4 (B) to Dual 128 (C) lowered garden PSNR from 15.62 to 13.39 dB. At frame 17 the cat faces away in A and B but toward the camera in C.
That change moves many pixels even when the fur remains sharp.

![Garden frame 17. The cat faces the camera in C and E.](media/garden-frame.png)

Boxing PSNR rose by 0.37 dB. At frame 41, compare the blue cat's stance and helmet across A/D, B/F and C/E.
Each pair shares its high-noise expert.

![Boxing frame 41. Each column shares the same high-noise precision.](media/boxing-frame.png)

## 4. Where did the trajectories diverge?

**Swap one expert.** Starting from C, restoring the high-noise expert to BF16 (D) raised PSNR by about 13 dB in both cases.
Restoring only the low-noise expert (E) changed PSNR by less than 0.13 dB.

**Replay identical inputs.** At each step we fed both quantized models the BF16 latent and compared their guided predictions.
Then we let each model carry its own updates forward. Lower normalized mean squared error (NMSE) is better.

| Case | BF16 input, mean prediction NMSE · B → C | Independent runs, final latent NMSE · B → C |
|---|---:|---:|
| Garden | 0.01395 → **0.01156** | **0.326** → 0.510 |
| Boxing | 0.02316 → **0.01738** | 0.829 → **0.751** |

On garden step 1, Dual already had higher prediction error (0.0255 vs 0.0114).
By step 6, Dual was better on the shared input but worse on its own trajectory.
On boxing step 1, Dual had lower error (0.102 vs 0.245). The shaded region marks high-noise steps.

![Garden prediction, latent and block errors](media/garden-trace.png)

![Boxing prediction, latent and block errors](media/boxing-trace.png)

## 5. Conclusion

For these two prompts, **D was the closest quantized configuration to BF16**.
If both experts must use FP4, evaluate early denoising steps alongside average weight error.
One seed per prompt cannot establish a perceptual quality ranking or native FP4 speed.

[Follow-up experiment · High-noise calibration and 50 vs 200 iterations](EARLY.md)

<details>
<summary>Reproduction and metric definitions</summary>

From the repo root, install the project, Diffusers, imageio[ffmpeg], Pillow and Matplotlib. Set MODEL to the local model directory including its README.md. The full run uses eight GPUs.

```bash
export PYTHONPATH="$PWD"
OMP_NUM_THREADS=4 python examples/dual_scale/trajectory.py "$MODEL" traces
for case in garden boxing; do
    python examples/dual_scale/analyze.py traces "$case"
    python examples/dual_scale/plot.py traces/"$case"
done
```

Garden reproduces wan.py including its VAE cast. Boxing uses a directly loaded FP32 VAE, 1280×720,
81 frames, 40 steps, guidance 4/3, 16 fps and the checkpoint scheduler. Both use seed 42.
All runs in each case share initial noise and text embeddings. A–F evolve independently.
TF_MX and TF_DUAL evaluate B and C on A's exact input at every step and discard the update.
A replay therefore has no independent output video or post-step error.

The step CSV files record NMSE and cosine similarity against A for the incoming latent,
guided model prediction (cfg), and updated latent (post). The block CSV files sample every
256th token of each conditional block output across all channels. They include effects from preceding blocks.
Mean errors weight steps equally. High and low rows follow the actual scheduler threshold.
The plot shows the two replay curves in the colors of B and C. Overlapping curves can hide one another.

One GPU suffices for the [single-layer benchmark](results.csv) and three garden runs.

```bash
export PYTHONPATH="$PWD"
python examples/dual_scale/layer.py "$MODEL"
for mode in bf16 mx dual; do
    python examples/dual_scale/wan.py "$MODEL" results "$mode" --group 128
done
python examples/dual_scale/compare.py results
```

</details>

<details>
<summary>Packing and HiFloat conversion</summary>

This experiment compares weight reconstruction with BF16 compute. It does not require a special GEMM kernel.
The Python API is separate from AutoRound scheme registration. Start with
[quantize and Packed.decode](../../auto_round/data_type/dual_scale.py), then read
[decode_hif4, decode_hif8 and convert](../../auto_round/data_type/hifloat.py).

For W[N,K], each group of 32 contiguous K entries shares one E8M0 byte.
The reconstructed weight equals the FP32 outer scale times 2 raised to the stored exponent minus 127
times the E2M1 value. Two elements share a byte, even index in the low nibble.
Group 0 disables the outer scale, -1 selects one per tensor, and positive sizes must be multiples of 32 dividing K.
Search 0 uses peak/6 for the outer scale and rounds inner exponents up.
Positive search also evaluates the adjacent smaller exponent and as many logarithmically spaced outer scales
in [1,2) as requested. Selection minimizes squared reconstruction error.
The packed safetensors layout is experimental. Wan's optional --export writes one file per selected matrix.
Use Packed.load(path).decode() to reconstruct it. Other parameters still require the source model.

One matrix per safetensors file. HiF8 uses uint8 data[N,K] with the
[default dot prefix](https://arxiv.org/abs/2409.16626).
For [HiF4](https://arxiv.org/abs/2602.11287), set G=K/64 and supply uint8 data[N,32G],
e6m2[N,G], e1_8[N,G] and e1_16[N,2G]. Pack earlier elements into lower bits.
The external layout must be normalized to this contract, including any external scaling.
No vendor-specific checkpoint layout has been verified.
Group 64 uses the decoded E6M2 as a candidate. Set --search 0 to keep it fixed.
Optional activations[...,K] weight errors by the mean squared input per channel.
This is diagonal calibration without learned rounding. Use --group 0 for plain MXFP4
or --target-format e4m3 or e5m2 for MXFP8. Nonfinite inputs are rejected before quantization.

```bash
python examples/dual_scale/convert.py input.safetensors output.safetensors --group 64
```

</details>
