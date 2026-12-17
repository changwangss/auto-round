# Dual-scale MXFP4 in Wan2.2: weight reconstruction and denoising accuracy

[中文报告](README_CN.md) · [Results](ablation.csv) · [Step metrics](steps.csv) · [Block metrics](blocks.csv)

## 1. What we tested

### 1.1 Weight reconstruction

The initial [single-layer benchmark](results.csv) measured quantization error in the 5,120 × 5,120 weight matrix
`transformer.blocks.0.attn1.to_q.weight` of [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers).
This matrix projects hidden states into self-attention queries across all heads in the high-noise expert's first Transformer block.

Both formats use E2M1 weights and one E8M0 scale per 32 consecutive weights along the input dimension.
**Dual 128** adds a shared FP32 scale for each group of four such blocks.
Both quantizers evaluate two adjacent E8M0 exponents per block and select the lower reconstruction error.

Dual 128 reduced single-layer error by **18.4%** relative to MXFP4. We extended the measurement to
[400 linear layers per expert](wan_results.csv). For each expert, we divided the total squared reconstruction
error by the total squared norm of the original BF16 weights. Lower normalized mean squared error (NMSE) indicates more accurate reconstruction.

| Scope | MXFP4 NMSE | Dual 128 NMSE | Relative reduction |
|---|---:|---:|---:|
| High-noise block 0 · `attn1.to_q` | 0.011964 | 0.009765 | **18.4%** |
| High-noise expert · 400 layers | 0.012449 | 0.010103 | **18.9%** |
| Low-noise expert · 400 layers | 0.012245 | 0.009945 | **18.8%** |

### 1.2 Video generation protocol

The roughly 19% reduction in weight NMSE across both experts motivated an end-to-end evaluation.
We measured how closely each quantized model reproduced the BF16 video under identical initial noise and text conditioning.
All runs used reconstructed weights and BF16 matrix multiplication on NVIDIA B200 GPUs.

[![Garden cat · BF16, MXFP4 and Dual Scale 128 from left to right](media/garden-three.webp)](media/garden-three.mp4)

**Garden cat · BF16, MXFP4 and Dual Scale 128 from left to right** · [Watch MP4 · 16 fps](media/garden-three.mp4)

| Case | Resolution | Frames | High / low noise steps |
|---|---|---:|---:|
| Garden cat | 832 × 480 | 33 | 10 / 20 |
| Boxing cats · model card example | 1280 × 720 | 81 | 13 / 27 |

Both cases used seed 42 and 16 fps. Classifier-free guidance scales were 4.0 for the high-noise expert and 3.0 for the low-noise expert.

## 2. Expert precision ablation

Runs B and C compare the two FP4 formats. Runs D–F vary one expert at a time to isolate the contribution of each denoising stage.
PSNR measures pixel agreement with the corresponding BF16 reference on RGB frames before video encoding. Higher values indicate closer agreement.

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

## 3. Weight accuracy and video fidelity

Despite similar reductions in weight NMSE, the two prompts produced different PSNR trends.
For the garden scene, switching from MXFP4 to Dual 128 reduced PSNR by **2.23 dB**.
At frame 17, the cat faces away from the camera in A and B and toward it in C.
This change in orientation affects pixel correspondence across much of the foreground.

![Garden frame 17. The cat faces the camera in C and E.](media/garden-frame.png)

For the boxing scene, Dual 128 increased PSNR by **0.37 dB**.
At frame 41, the stance and headgear of the cat in blue remain similar within each pair that shares the high-noise configuration (A/D, B/F, C/E).

![Boxing frame 41. Each column shares the same high-noise precision.](media/boxing-frame.png)

## 4. Denoising trajectory analysis

**Expert sensitivity.** With the low-noise expert fixed at Dual 128, restoring BF16 precision in the high-noise expert
(C → D) increased PSNR by 12.95 dB for the garden scene and 13.52 dB for the boxing scene.
Restoring BF16 only in the low-noise expert (C → E) changed PSNR by less than 0.13 dB in either case.

**Single-step and accumulated error.** In teacher-forced evaluation, both models received the BF16 latent at each step.
We averaged the NMSE of their guided predictions over the denoising schedule.
In free-running evaluation, each model propagated its own latent updates. We measured final latent NMSE relative to BF16.

| Case | BF16 input, mean prediction NMSE · B → C | Independent runs, final latent NMSE · B → C |
|---|---:|---:|
| Garden | 0.01395 → **0.01156** | **0.326** → 0.510 |
| Boxing | 0.02316 → **0.01738** | 0.829 → **0.751** |

The garden scene illustrates why mean prediction error can be misleading.
At the first step, Dual 128 had higher prediction NMSE than MXFP4 (0.0255 vs. 0.0114).
By step 6, Dual 128 had lower error on the shared BF16 input (0.0133 vs. 0.0190) but higher error on its own trajectory (0.230 vs. 0.170).
For the boxing scene, Dual 128 had lower first-step error (0.102 vs. 0.245). Shading denotes the high-noise stage.

![Garden prediction, latent and block errors](media/garden-trace.png)

![Boxing prediction, latent and block errors](media/boxing-trace.png)

## 5. Conclusions and limitations

**High-noise expert precision had the largest effect on agreement with BF16 in both cases.**
Dual 128 improved weight reconstruction and mean prediction accuracy on shared inputs, but neither metric consistently predicted final video PSNR.
These results motivate measuring early denoising errors when calibrating both experts for FP4.

The study covers two prompts and one seed per prompt. PSNR alone cannot establish perceptual quality.
The experiments do not measure native FP4 throughput.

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
