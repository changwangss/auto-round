# Dual-scale MXFP4 reference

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

## Run from the repository root

Use a local Wan2.2-T2V-A14B-Diffusers directory and a GPU that fits the complete pipeline.
Install the project with Diffusers, imageio[ffmpeg] and Pillow. Set MODEL to the model path.

```bash
export PYTHONPATH="$PWD"
python examples/dual_scale/layer.py "$MODEL"
for mode in bf16 mx dual; do
    python examples/dual_scale/wan.py "$MODEL" results "$mode" --group 128
done
python examples/dual_scale/compare.py results
python examples/dual_scale/convert.py input.safetensors output.safetensors --group 64
```

The Wan script changes Linear weights inside both experts' transformer blocks only.
It uses seed 42, 832×480, 33 frames at 16 fps, 30 steps and guidance 4/3.
The comparison uses pre-encode RGB pixels. Pixel similarity to one BF16 sample does not measure general video quality.

## HiFloat input contract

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

See [measured results](results.csv).

## Wan T2V pilot on NVIDIA B200

[Full run](wan_results.csv) uses the prompt in wan.py. Each expert's NMSE is the sum of squared
weight errors divided by the sum of squared original weights across 400 Linear layers, after rounding
reconstructed weights back to BF16. Group 128 reduced NMSE by 18.9% and 18.8% versus plain MXFP4.
Pre-encode RGB MAE increased from 0.1162 to 0.1521 on [0,1] pixels. PSNR dropped from 15.62 to 13.39 dB.
At frame 17 the cat faced the camera in the dual-scale sample and faced away in both other samples.
Composition changed, so this single seed does not establish a quality ranking. No native FP4 speed was measured.

## Denoising and expert ablation

Use eight free GPUs with enough memory for a full BF16 model on each. This experiment used B200 GPUs.
The local model directory must include the [Wan model card](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers)
with the Diffusers boxing prompt pair. The two cases share a seed, but use different shapes and schedules.
Compare each case to its own reference.

```bash
export PYTHONPATH="$PWD"
OMP_NUM_THREADS=4 python examples/dual_scale/trajectory.py "$MODEL" traces
for case in garden boxing; do
    python examples/dual_scale/analyze.py traces "$case"
    python examples/dual_scale/plot.py traces/"$case"
done
```

| Run | High noise | Low noise |
|---|---|---|
| A | BF16 | BF16 |
| B | MXFP4 | MXFP4 |
| C | Dual 128 | Dual 128 |
| D | BF16 | Dual 128 |
| E | Dual 128 | BF16 |
| F | MXFP4 | Dual 128 |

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

[Summary](ablation.csv) · [Step metrics](steps.csv) · [Block means by stage](blocks.csv)

At seed 42, D was closest to A among quantized runs in both cases (26.33 and 24.68 dB).
Changing only the low-noise expert shifted PSNR by less than 0.13 dB for C vs E and B vs F.
On identical BF16 inputs, dual-scale reduced mean guided prediction NMSE in both cases.
Free-running PSNR fell for garden and rose for boxing compared with plain MXFP4.
These two samples cannot rank perceptual quality. The videos and model weights stay local.
