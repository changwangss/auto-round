# Hadamard 变换对 W4A4 精度的影响

[评估计划](README_CN.md) · [English](HMT.md) · [配对数据](hmt.csv) · [分层消融](hmt_scope.csv)

## Wan2.2 视频一致性

保持权重和激活格式不变，只切换是否使用全层 HMT。PSNR 相对同一提示词和 seed 42 的 BF16 视频计算，越高越接近参考。

| W4A4 格式 | 花园猫无 HMT | 花园猫全层 HMT | 拳击猫无 HMT | 拳击猫全层 HMT |
|---|---:|---:|---:|---:|
| 标准 MXFP4 | 14.208 | 14.745 | 11.138 | 10.814 |
| 双级 128 | 13.308 | **15.753** | 10.853 | **11.254** |

双级加 HMT 后，花园猫提升 2.45 dB，拳击猫提升 0.40 dB。标准 MXFP4 在花园猫上提升 0.54 dB，在拳击猫上下降 0.32 dB。两侧都加 HMT 后，双级相对标准分别高 1.01 和 0.44 dB。拳击猫的服装、动作仍与 BF16 存在差异。样本只覆盖两个提示词各一个种子。

[花园猫对比](media/hmt-garden.mp4) · [拳击猫对比](media/hmt-boxing.mp4)

左列为标准 MXFP4，右列为双级。上排是未加 HMT 的 W4A4 基线，下排给两个专家 block 内的全部 800 个线性层加 HMT。

![花园猫 HMT 前后对比](media/hmt-garden.webp)

![拳击猫 HMT 前后对比](media/hmt-boxing.webp)

## 哪些自注意力投影适合加 HMT？

花园猫的分层消融保持所有 block 线性层为 W4A4，只改变哪些层的权重和输入在量化前做变换。两个局部方案只覆盖高噪声专家 40 个 block 的自注意力层。全层方案还覆盖交叉注意力、前馈网络及低噪声专家。文本编码器、VAE 和 block 外的投影保持不变。

| HMT 范围 | 层数 | 标准 PSNR (dB) | 双级 PSNR (dB) | 标准首步 CFG NMSE | 双级首步 CFG NMSE |
|---|---:|---:|---:|---:|---:|
| 无 | 0 | 14.208 | 13.308 | 0.02356 | 0.04891 |
| 全部 block 线性层 | 800 | 14.745 | **15.753** | **0.01817** | **0.01157** |
| 仅 V 投影 | 40 | 13.529 | 13.362 | 0.03273 | 0.02791 |
| V 与输出投影 | 80 | **14.771** | 14.072 | 0.02617 | 0.02471 |

[此前的 W4A16 实验](projection_probe.csv)逐类恢复自注意力投影到 BF16。花园猫首步受输出投影影响最大，拳击猫受 V 投影影响最大，因此优先验证这两类投影。只给 V 加 HMT，双级收益很小，标准 MXFP4 的 PSNR 反而下降。标准 MXFP4 同时给 V 和输出投影加 HMT，PSNR 与全层方案相差不到 0.03 dB，猫也和 BF16 一样背向镜头。双级全层 HMT 的 PSNR 最高，但猫朝向镜头。仅看 PSNR 无法判断主体朝向是否保留。

[五组同步对比，16 fps](media/garden-scope.mp4) · 上排为标准，下排为双级。从左到右依次为 BF16、无 HMT、全层、仅 V、V 与输出投影。

![花园猫 HMT 分层对比](media/garden-scope.webp)

### 花园猫的朝向

**四种双级方案都没有恢复 BF16 的背面视角。** [双级方案单独对比](media/garden-dual-only.mp4)从左到右为 BF16、无 HMT、全层 HMT、仅 V、V 与输出投影。四种双级配置均使用 W4A4，种子为 42。

![BF16 与四种双级 W4A4 方案](media/garden-dual-only.webp)

[三栏同步视频](media/garden-bf16-all-vo.mp4)从左到右为 BF16、标准 MXFP4 全层 HMT、标准 MXFP4 仅高噪声 V 与输出投影 HMT。下图依次为第 1、17、33 帧。中列与右列的 PSNR 只差 0.026 dB，猫的朝向却不同。原始标准 W4A4 不加 HMT 也保留了背向镜头的姿态。这里比较的是不同配置分别生成的结果。

![BF16 与两种 HMT 范围下的花园猫朝向](media/orientation.jpg)

### 拳击猫的分层对照

| PSNR（dB） | 无 HMT | 全层 | 仅 V | V 与输出投影 |
|---|---:|---:|---:|---:|
| 标准 MXFP4 | **11.138** | 10.814 | 10.860 | 10.885 |
| 双级 MXFP4 | 10.853 | **11.254** | 11.092 | 11.176 |

双级只变换高噪声专家的 V 和输出投影时，PSNR 比全层低 0.078 dB。标准 MXFP4 的三种 HMT 配置均低于无 HMT 基线。

[拳击猫分层视频](media/boxing-scope.mp4) · [逐组数据](boxing_scope.csv)

![拳击猫 HMT 分层对比](media/boxing-scope.webp)

## Qwen3-8B 语言建模

WikiText-2 困惑度越低越好。相同的 146 段文本共计 298,862 个预测，全部 252 个 Transformer block 线性层参与变换。

| W4A4 格式 | 无 HMT | 全层 HMT |
|---|---:|---:|
| 标准 MXFP4 | 10.995 | 11.330 |
| 双级 128 | 10.562 | 11.077 |

两种格式加 HMT 后困惑度均升高。仅比较加 HMT 的两组，双级优于标准。此前[标准权重配双级激活](W4A4_CN.md)的 10.477 仍是已测 W4A4 组合中最低的困惑度。

## 方法与复现

沿输入通道每 128 个值分组。H 是固定的归一化 Hadamard 矩阵。将 X 和 W 分别变换为 XHᵀ 和 WHᵀ，精确算术下线性层输出保持不变。权重在量化前变换，激活在推理时变换后再计算动态 scale。变换以 FP32 计算，转回 BF16 后量化。整个过程无需校准样本。实验未测量在线激活变换的性能开销。

沿用 [W4A4 基线的量化格式、提示词、seed 42、评估文本和 BF16 参考](W4A4_CN.md)。各组权重与激活采用相同格式。按基线页说明先生成一次 Wan BF16 参考。最后两条命令复现分层对照。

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
