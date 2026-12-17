# Wan2.2 高噪声专家校准

[English](EARLY.md) · [视频指标](early_scores.csv) · [40 个 block 的校准记录](early_loss.csv) · [迭代次数对照](budget.csv)

## 实验设计

本实验评估去噪时间步的采样策略对高噪声专家校准效果的影响。两个专家均采用 Dual 128，低噪声专家固定使用最小化权重均方误差（MSE）得到的量化权重。
本页 A–E 为校准实验编号，与[专家精度消融实验](README_CN.md)独立。

B 组采用调度器生成的 8 步序列，其中 3 步调用高噪声专家。C–E 组保留原始 40 步序列。
C 组仅采样前 8 步，D 组均匀采样全部 13 个高噪声步，E 组提高早期时间步的采样频率。四组均对每个 Transformer 块执行 50 次参数更新。

## 校准结果

| 实验 | 校准方式 | 高噪声步数 | 保留校准权重的块数 | 花园猫 PSNR | 拳击猫 PSNR |
|---|---|---:|---:|---:|---:|
| A | MSE 基线 | 0 | 0 | 13.39 | 11.16 |
| B | 独立 8 步调度 | 3 | 12 | 13.97 | 12.58 |
| C | 40 步调度的前 8 步 | 8 | 9 | 14.49 | 12.49 |
| D | 高噪声阶段均匀采样 | 13 | 2 | 13.71 | 12.19 |
| E | 高噪声阶段早期加权 | 13 | 16 | 14.01 | 12.68 |

PSNR 单位为 dB，按编码前的 RGB 帧与 BF16 比较。A 的输出与上轮 Dual/Dual 逐字节一致。
花园猫用 30 步，拳击猫用 40 步，各跑一次 seed 42。

### 花园猫 · [MP4](media/early-garden.mp4)

[![花园猫校准对比](media/early-garden.webp)](media/early-garden.mp4)

花园猫场景中，C 组的 PSNR 最高，相对 A 组提高 1.10 dB。第 17 帧中，C 组的猫呈侧面，BF16 基准中的猫背向镜头。

### 拳击猫 · [MP4](media/early-boxing.mp4)

[![拳击猫校准对比](media/early-boxing.webp)](media/early-boxing.mp4)

拳击猫场景中，E 组的 PSNR 最高，相对 A 组提高 1.52 dB，相对 B 组提高 0.10 dB。两个场景中表现最佳的采样策略不同。

## 迭代次数对重建误差的影响

选取 E 组的 4 个 Transformer 块，从相同初始权重出发，分别迭代 50 次和 200 次。各组按自身迭代次数线性衰减学习率。根据校准集 NMSE 选取权重后，在一条未参与训练的帆船场景提示词上评估各块的输出误差。

| Block | 留出 NMSE，50 次 | 留出 NMSE，200 次 | 变化 |
|---|---:|---:|---:|
| 0 | 0.0001793 | 0.0001783 | −0.5% |
| 19 | 0.0008267 | 0.0011791 | +42.6% |
| 22 | 0.0006886 | 0.0008595 | +24.8% |
| 39 | 0.0000303 | 0.0000200 | −33.8% |

迭代次数增加至 200 次后，四个块的校准误差均下降。留出样本上，第 19、22 块的误差增大，第 39 块的误差减小，第 0 块变化较小。本项对照仅评估分块重建误差，未测量 200 次迭代后的端到端视频质量。

## 方法

[early.py](early.py) 在实验性的逐块重建循环中使用 AutoRound SignSGD。三条校准提示词与评测提示词分开，分辨率 448 × 256，9 帧，正负提示词配对。
用 BF16 提供每个 block 的输入和目标，固定 E8M0 指数，学习 E2M1 舍入和 FP32 一级 scale 的相对变化。舍入参数和一级缩放因子的学习率分别从 0.01 和 0.001 线性衰减。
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
