# Wan2.2 · High-noise expert calibration

[Evaluation plan](README.md) · [中文](EARLY_CN.md) · [Video metrics](early_scores.csv) · [All 40 blocks](early_loss.csv) · [Iteration study](budget.csv)

## Experimental design

This study evaluates how timestep selection affects calibration of the high-noise expert.
Both experts use dual-scale MXFP4 with groups of 128. The low-noise expert retains its MSE-optimized weights throughout.
Run labels A–E refer to this study and differ from those in the [expert precision ablation](W4A16.md).

Run B uses the scheduler's native eight-step sequence, of which three steps invoke the high-noise expert.
Runs C–E preserve the 40-step sequence. C samples the first eight steps, D samples all 13 high-noise steps uniformly,
and E assigns higher sampling probabilities to earlier steps. All four calibration runs use 50 updates per Transformer block.

## Calibration results

| Run | Calibration | High-noise timesteps | Blocks retaining calibrated weights | Garden PSNR | Boxing PSNR |
|---|---|---:|---:|---:|---:|
| A | MSE baseline | 0 | 0 | 13.39 | 11.16 |
| B | Native 8-step schedule | 3 | 12 | 13.97 | 12.58 |
| C | First 8 of 40 | 8 | 9 | 14.49 | 12.49 |
| D | Uniform high-noise sampling | 13 | 2 | 13.71 | 12.19 |
| E | Early-step weighting | 13 | 16 | 14.01 | 12.68 |

PSNR (dB) measures agreement with BF16 before video encoding. Run A reproduced the previous Dual/Dual output exactly.
Each evaluation prompt used seed 42 once. The garden evaluation used 30 steps, boxing used 40.

### Garden · [MP4](media/early-garden.mp4)

[![Garden calibration comparison](media/early-garden.webp)](media/early-garden.mp4)

Run C achieved the highest garden PSNR (+1.10 dB relative to A). At frame 17, the cat remained in profile, while the BF16 reference showed a rear view.

### Boxing · [MP4](media/early-boxing.mp4)

[![Boxing calibration comparison](media/early-boxing.webp)](media/early-boxing.mp4)

Run E achieved the highest boxing PSNR (+1.52 dB relative to A and +0.10 dB relative to B). The two prompts favored different schedules.

## Sensitivity to the number of updates

For four blocks in run E, we compared 50 and 200 updates from identical initial weights. Each run used its own linear learning rate decay. We selected checkpoints by calibration NMSE and measured block output NMSE on a held-out sailing prompt.

| Block | Held-out NMSE, 50 | Held-out NMSE, 200 | Change |
|---|---:|---:|---:|
| 0 | 0.0001793 | 0.0001783 | −0.5% |
| 19 | 0.0008267 | 0.0011791 | +42.6% |
| 22 | 0.0006886 | 0.0008595 | +24.8% |
| 39 | 0.0000303 | 0.0000200 | −33.8% |

Extending calibration to 200 updates reduced training error in all four blocks. On the held-out prompt, error increased in blocks 19 and 22, decreased in block 39 and changed little in block 0. This comparison covers block reconstruction only. We did not evaluate end-to-end video quality at 200 updates.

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

## Calibration across seeds

We repeated schedule E on seeds 42, 43 and 44. Each entry is the mean of three PSNR measurements in dB against the BF16 video for the same prompt and seed. [Per-seed results](offline.csv)

| Dual-scale W4A16 | Rounding / scale learning rate | Garden | Boxing |
|---|---|---:|---:|
| Weight MSE search only | — | 13.832 | 11.754 |
| 3 manual prompts | 0.01 / 0.001 | 13.847 | 12.114 |
| 16 OpenS2V captions | 0.002 / 0.0002 | **14.832** | **13.011** |

The OpenS2V configuration improved PSNR in all six matched comparisons against the uncalibrated dual baseline. It changed both the prompts and learning rates. Repeated calibration at seed 42 produced slightly different videos, so small differences need replication. A matched standard MXFP4 calibration run is still needed to isolate the benefit of the outer scale.
