# Wan2.2 高噪声专家校准

[English](EARLY.md) · [视频指标](early_scores.csv) · [40 个 block 的校准记录](early_loss.csv) · [迭代次数对照](budget.csv)

保留原始 40 步调度，能否改善双级 MXFP4？五组都使用 Dual 128，低噪声专家固定用 MSE 权重，只改变高噪声专家的校准方式。
本页 A–E 表示校准策略，独立于[前一轮精度消融](README_CN.md)的编号。

## 结果

| 实验 | 校准方式 | 高噪声步数 | 更新的 block 数 | 花园猫 PSNR | 拳击猫 PSNR |
|---|---|---:|---:|---:|---:|
| A | MSE 基线 | 0 | 0 | 13.39 | 11.16 |
| B | 原生 8 步 | 3 | 12 | 13.97 | 12.58 |
| C | 40 步取前 8 步 | 8 | 9 | 14.49 | 12.49 |
| D | 40 步取全部高噪声步 | 13 | 2 | 13.71 | 12.19 |
| E | 40 步，早期加权 | 13 | 16 | 14.01 | 12.68 |

PSNR 单位为 dB，按编码前的 RGB 帧与 BF16 比较。A 的输出与上轮 Dual/Dual 逐字节一致。
花园猫用 30 步，拳击猫用 40 步，各跑一次 seed 42。

### 花园猫 · [MP4](media/early-garden.mp4)

[![花园猫校准对比](media/early-garden.webp)](media/early-garden.mp4)

C 组最接近 BF16，但第 17 帧的猫只转向侧面，仍未恢复 BF16 的背向构图。

### 拳击猫 · [MP4](media/early-boxing.mp4)

[![拳击猫校准对比](media/early-boxing.webp)](media/early-boxing.mp4)

E 组比 MSE 基线提高 1.52 dB，比原生 8 步高 0.10 dB。两个场景的最佳配置不同，尚无法确定哪种采样方式更稳定。

## 需要 200 次迭代吗？

从 E 组抽取 4 个 block，各自从相同初值分别跑完 50 次和 200 次学习率衰减。
按校准误差选出权重后，用一条未参与训练的帆船提示词验证。

| Block | 留出 NMSE，50 次 | 留出 NMSE，200 次 | 变化 |
|---|---:|---:|---:|
| 0 | 0.0001793 | 0.0001783 | −0.5% |
| 19 | 0.0008267 | 0.0011791 | +42.6% |
| 22 | 0.0006886 | 0.0008595 | +24.8% |
| 39 | 0.0000303 | 0.0000200 | −33.8% |

200 次使四层的校准误差都下降了，留出误差却有升有降。首轮筛选建议用 50 次，再用独立提示词判断哪些层值得延长训练。
200 次只测了单个 block 的重建误差。

## 方法

[early.py](early.py) 在实验性的逐块重建循环中使用 AutoRound SignSGD。三条校准提示词与评测提示词分开，分辨率 448 × 256，9 帧，正负提示词配对。
用 BF16 提供每个 block 的输入和目标，固定 E8M0 指数，学习 E2M1 舍入和 FP32 一级 scale 的相对变化。两组学习率从 0.01 和 0.001 线性衰减。
在第 0、10、25、50 次按未加权的平均校准 NMSE 选优，实际只选中第 0 和 50 次。E 组对第 1–3、4–6、7–13 步按 4:2:1 采样。

从仓库根目录复现。每条命令使用一张 GPU，REF 指向上一轮 trajectory.py 的输出目录。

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
