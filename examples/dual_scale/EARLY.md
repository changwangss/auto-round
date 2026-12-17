# Wan2.2 · High-noise expert calibration

[中文](EARLY_CN.md) · [Video metrics](early_scores.csv) · [All 40 blocks](early_loss.csv) · [Iteration study](budget.csv)

We tested whether retaining the original 40-step schedule improves dual-scale MXFP4.
All five runs use Dual 128 for both experts. Only the high-noise expert changes.
Letters here refer to calibration strategies, independently of the [precision ablation](README.md).

## Results

| Run | Calibration | High-noise timesteps | Blocks updated | Garden PSNR | Boxing PSNR |
|---|---|---:|---:|---:|---:|
| A | MSE baseline | 0 | 0 | 13.39 | 11.16 |
| B | Native 8 | 3 | 12 | 13.97 | 12.58 |
| C | First 8 of 40 | 8 | 9 | 14.49 | 12.49 |
| D | All high steps of 40 | 13 | 2 | 13.71 | 12.19 |
| E | Early weighted, 40 | 13 | 16 | 14.01 | 12.68 |

PSNR in dB compares pre-encode RGB with BF16. The baseline matched the previous Dual/Dual output byte for byte.
Each evaluation prompt used seed 42 once. The garden evaluation used 30 steps, boxing used 40.

### Garden · [MP4](media/early-garden.mp4)

[![Garden calibration comparison](media/early-garden.webp)](media/early-garden.mp4)

C scored highest on garden. The cat turned sideways at frame 17 instead of walking away as in BF16.

### Boxing · [MP4](media/early-boxing.mp4)

[![Boxing calibration comparison](media/early-boxing.webp)](media/early-boxing.mp4)

E gained 1.52 dB over the MSE baseline and 0.10 dB over native 8. The best schedule differed between prompts.

## Is 200 iterations worth it?

We ran independent 50- and 200-update learning rate schedules for four blocks under E.
Both start from the same weights. We selected checkpoints by calibration NMSE, then evaluated one unseen sailing prompt.

| Block | Held-out NMSE, 50 | Held-out NMSE, 200 | Change |
|---|---:|---:|---:|
| 0 | 0.0001793 | 0.0001783 | −0.5% |
| 19 | 0.0008267 | 0.0011791 | +42.6% |
| 22 | 0.0006886 | 0.0008595 | +24.8% |
| 39 | 0.0000303 | 0.0000200 | −33.8% |

All four calibration losses improved with 200 updates. Held-out performance varied by block.
Start with 50 for screening and validate longer runs on separate prompts.
The 200-update test measured block reconstruction only.

## Method

[early.py](early.py) uses AutoRound SignSGD in an experimental block reconstruction loop.
The three calibration prompts differ from the evaluation prompts. Each uses 448 × 256, 9 frames and both guidance branches.
BF16 supplies block inputs and targets. The optimizer updates E2M1 rounding and relative FP32 scales
with fixed E8M0 exponents. Learning rates decay linearly from 0.01 and 0.001.
Each block keeps the lowest unweighted calibration NMSE at 0, 10, 25 or 50 updates.
Only checkpoints 0 and 50 were selected. In E, sampling frequencies for steps 1–3, 4–6 and 7–13 are 4:2:1.

Run from the repository root on one GPU. Set REF to the output directory of trajectory.py.

```bash
export PYTHONPATH="$PWD"
for job in A B C D E; do
    python examples/dual_scale/early.py "$MODEL" calibration "$job"
done
for case in garden boxing; do
    python examples/dual_scale/early_compare.py calibration/"$case" "$REF/$case"
done
python examples/dual_scale/budget.py "$MODEL" calibration/budget.json
```
