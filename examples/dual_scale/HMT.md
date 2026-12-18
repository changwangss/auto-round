# Hadamard transforms for W4A4 weights and activations

[Evaluation plan](README.md) · [中文](HMT_CN.md) · [Paired measurements](hmt.csv) · [Scope ablation](hmt_scope.csv)

## Wan2.2 video fidelity

Each pair holds the weight and activation format fixed and changes only the Hadamard transform (HMT). Higher PSNR in dB indicates closer pixel agreement with the same prompt and BF16 seed 42 reference.

| W4A4 format | Garden baseline | Garden HMT | Boxing baseline | Boxing HMT |
|---|---:|---:|---:|---:|
| Standard MXFP4 | 14.208 | 14.745 | 11.138 | 10.814 |
| Dual 128 | 13.308 | **15.753** | 10.853 | **11.254** |

Full HMT improved dual-scale PSNR by 2.45 dB on garden and 0.40 dB on boxing. For standard MXFP4, garden gained 0.54 dB and boxing lost 0.32 dB. With HMT enabled on both formats, dual led by 1.01 and 0.44 dB respectively. Clothing and movement in boxing still differ from BF16. These results cover two prompts and one seed.

[Garden comparison](media/hmt-garden.mp4) · [Boxing comparison](media/hmt-boxing.mp4)

The left column uses standard MXFP4 and the right uses dual scales. The top row is the unrotated W4A4 baseline. The bottom row applies HMT to all 800 block linear layers.

![Garden W4A4 before and after HMT](media/hmt-garden.webp)

![Boxing W4A4 before and after HMT](media/hmt-boxing.webp)

## Which attention projections benefit?

On the garden prompt, we kept every block linear layer in W4A4 and changed only the set of inputs and weights rotated before quantization. The two selective runs cover self-attention in the 40 high-noise blocks. The full run also covers cross-attention, feed-forward layers and the low-noise expert. Text encoder, VAE and projections outside the blocks are unchanged.

| Rotated projections | Count | MX PSNR (dB) | Dual PSNR (dB) | MX first-step CFG NMSE | Dual first-step CFG NMSE |
|---|---:|---:|---:|---:|---:|
| None | 0 | 14.208 | 13.308 | 0.02356 | 0.04891 |
| All block linears | 800 | 14.745 | **15.753** | **0.01817** | **0.01157** |
| Value only | 40 | 13.529 | 13.362 | 0.03273 | 0.02791 |
| Value and output | 80 | **14.771** | 14.072 | 0.02617 | 0.02471 |

In an [earlier W4A16 probe](projection_probe.csv), restoring each self-attention projection to BF16 separately gave the largest first-step improvements for the output projection on garden and V on boxing. That motivated the selection here. Rotating V alone gave little benefit for dual scales and reduced PSNR for standard MXFP4. For standard MXFP4, V plus output came within 0.03 dB of rotating all block linears. The cat faces away from the camera as in BF16. With dual scales the highest PSNR came from full HMT, yet the cat faces the camera. PSNR and subject orientation capture different aspects of the result.

[Five-way comparison at 16 fps](media/garden-scope.mp4) · Standard above, dual below. Columns show BF16, no HMT, full HMT, V only, V plus output.

![Effect of HMT placement on the garden cat](media/garden-scope.webp)

### Subject orientation on the garden prompt

**None of the four original dual-scale configurations reproduced the rear view of the BF16 cat.** The [dual-scale comparison](media/garden-dual-only.mp4) shows BF16 followed by W4A4 dual with no HMT, full HMT, V only, then V and output. All use seed 42.

![BF16 next to four dual-scale W4A4 variants](media/garden-dual-only.webp)

[Three-way video](media/garden-bf16-all-vo.mp4) with BF16 on the left, standard MXFP4 with full HMT in the center and standard MXFP4 with high-noise V and output HMT on the right. Rows show frames 1, 17 and 33. The center and right videos differ by only 0.026 dB, yet the cat faces opposite directions. Standard W4A4 without HMT also preserved the rear view. These are independent generations.

![The camera sees the back of the cat on the left and right, and its face in the center](media/orientation.jpg)

### Garden first-frame alignment

The garden prompt, generation seed 42, original 30-step schedule and 33-frame length are fixed. Frame 1 is the first decoded image before video compression. Orientation is assessed visually. PSNR is in dB.

| Configuration | Step 10 latent NMSE | Frame 1 PSNR | Video PSNR | Frame 1 orientation |
|---|---:|---:|---:|---|
| Dual | 0.006810 | 12.52 | 13.31 | front |
| Dual HMT | 0.003420 | 14.29 | 15.75 | front |
| BF16 prefix (1), then dual HMT | 0.001487 | 17.13 | 17.89 | rear |
| BF16 prefix (3), then dual HMT | 0.000925 | 17.22 | 18.96 | rear |
| Dual HMT, sign seed 1 | 0.002561 | 15.75 | 16.01 | rear |
| Dual HMT, sign seed 2 | 0.003224 | 16.16 | 16.31 | front |

Keeping both CFG branches in BF16 for the first denoising step restored the rear view and improved frame 1 by 2.84 dB over dual HMT. Extending the BF16 prefix to three steps added 0.10 dB on frame 1 and 1.08 dB over the video. The cat still faces away in frames 17 and 33 in both runs. Flowers, tail position and gait differ from the reference. Both runs require BF16 weights at inference.

The all-dual trials use a separate random ±1 sign per input channel in each high-noise linear layer. We apply the same fixed signs to weights and activations before HMT, leaving low-noise HMT unchanged. The sign seed is independent of the generation seed. This paired transformation preserves the linear operation in exact arithmetic and changes rounding errors after quantization. These observations cover one prompt and one generation seed.

**Sign seed 1 restored the rear view with dual-scale W4A4 throughout**, including frames 17 and 33. Sign seed 2 scored higher on frame 1 PSNR but produced a front view. PSNR alone cannot select the transform for this task. The next section includes the completed rerun of sign seed 3. The video shows BF16, dual, dual HMT, sign seed 1 and a one-step BF16 prefix followed by dual HMT, from left to right.

![Frame 1](media/align-first.jpg)

[MP4](media/align.mp4) · [CSV](first_align.csv)

```bash
script=examples/dual_scale/w4a4.py
python "$script" wan "$WAN" bf16 bf16 --scene garden
for n in 1 3; do
    python "$script" wan "$WAN" dual dual --scene garden --hmt all --bf16-steps "$n"
done
for n in 1 2; do
    python "$script" wan "$WAN" dual dual --scene garden --hmt all --sign-seed "$n"
done
```

### Can first-step CFG error predict orientation?

Six all-dual W4A4 candidates vary only the high-noise HMT signs (seeds 3 through 8). Generation seed 42 supplies the BF16 CFG reference at the first original step (t=999 of 30 steps). Previously viewed sign seeds 1 and 2 are excluded from selection. Global NMSE covers the entire prediction. Spatial NMSE uses the first temporal slice after 4×4 average pooling. Only selection requires a BF16 reference.

Both metrics selected sign seed 7 (global 0.01126, spatial 0.00846), so the two ranking methods cannot be distinguished here. Sign seed 3 is a fixed control. Generation seed 44 reuses sign seed 7 without reselection. Its BF16 cat faces the viewer, while the cat in seed 42 faces away.

| Generation seed | Sign seed | Step 10 latent NMSE | Frame 1 PSNR (dB) | Video PSNR (dB) |
|---|---|---:|---:|---:|
| 42 | unsigned | 0.003420 | 14.29 | 15.75 |
| 42 | 7 | 0.001786 | 16.89 | 17.40 |
| 42 | 3 | 0.005976 | 12.49 | 13.56 |
| 44 | unsigned | 0.001701 | 16.13 | 16.92 |
| 44 | 7 | 0.005869 | 11.96 | 13.36 |

For generation seed 42, original HMT and sign seed 3 both showed the cat facing the camera. Sign seed 7 recovered the rear view in frames 1, 17 and 33, gaining 2.60 dB on frame 1 and 1.65 dB on the video over original HMT. Tail motion and background still differ. With generation seed 44, original HMT preserved the front view. Switching to sign seed 7 cost 4.17 dB on frame 1 and 3.56 dB on the video. Sign seed 7 again produced a rear view, opposite to BF16. Selecting signs on a single example did not reliably preserve orientation across seeds.

The image shows frames 1, 17 and 33 from left to right. The video shows generation seed 42 above seed 44. Each row compares BF16, original HMT and sign seed 7.

![Frames 1, 17, 33](media/rank.jpg)

[CFG scores](probe.csv) · [PSNR](validation.csv) · [MP4](media/rank.mp4)

```bash
script=examples/dual_scale/w4a4.py
python "$script" wan "$WAN" bf16 bf16 --scene garden
for n in 1 2 3 4 5 6 7 8; do
    python "$script" wan "$WAN" dual dual --scene garden --hmt all --sign-seed "$n" --probe-only
done
python "$script" wan "$WAN" dual dual --scene garden --hmt all --probe-only
for n in 7 3; do
    python "$script" wan "$WAN" dual dual --scene garden --hmt all --sign-seed "$n"
done
python "$script" wan "$WAN" bf16 bf16 --scene garden --seed 44
python "$script" wan "$WAN" dual dual --scene garden --hmt all --seed 44
python "$script" wan "$WAN" dual dual --scene garden --hmt all --sign-seed 7 --seed 44
```

### HMT scope on the boxing prompt

| PSNR (dB) | No HMT | All | V only | V and output |
|---|---:|---:|---:|---:|
| Standard MXFP4 | **11.138** | 10.814 | 10.860 | 10.885 |
| Dual-scale MXFP4 | 10.853 | **11.254** | 11.092 | 11.176 |

For dual-scale MXFP4, rotating only the high-noise V and output projections came within 0.078 dB of full HMT. All three HMT variants reduced PSNR for standard MXFP4.

[Boxing comparison video](media/boxing-scope.mp4) · [Per-run metrics](boxing_scope.csv)

![HMT scope on the boxing prompt](media/boxing-scope.webp)

## Qwen3-8B language modeling

Lower WikiText-2 perplexity is better. Both runs cover 298,862 predictions over the same 146 sequences and transform all 252 Transformer block linear layers.

| W4A4 format | Baseline | Full HMT |
|---|---:|---:|
| Standard MXFP4 | 10.995 | 11.330 |
| Dual 128 | 10.562 | 11.077 |

Dual beats standard when both use HMT. However, HMT increases perplexity for both formats relative to their own baselines. [Standard weights with dual activations](W4A4.md) still have the lowest measured W4A4 perplexity at 10.477.

## Method and reproduction

For each group of 128 consecutive input channels, H is a fixed normalized Hadamard matrix. Replacing X and W with XHᵀ and WHᵀ preserves the linear output in exact arithmetic. We rotate weights before quantization and rotate each input at runtime before computing dynamic activation scales. The rotation uses FP32 and casts back to BF16 before quantization. It requires no calibration examples. We did not measure the runtime cost of activation rotation.

We reuse [the baseline formats, prompts, seed 42, evaluation text and BF16 references](W4A4.md). Each format applies to both weights and activations. Run the BF16 Wan reference once as described there. The last two commands replay the selective cases.

```bash
export PYTHONPATH="$PWD"
script=examples/dual_scale/w4a4.py
for fmt in mx dual; do
    python "$script" wan "$WAN" "$fmt" "$fmt" --hmt all
    python "$script" qwen Qwen/Qwen3-8B "$fmt" "$fmt" --hmt all --test test-00000-of-00001.parquet
    python "$script" wan "$WAN" "$fmt" "$fmt" --hmt high-v --scene both
    python "$script" wan "$WAN" "$fmt" "$fmt" --hmt high-vo --scene both
done
```
