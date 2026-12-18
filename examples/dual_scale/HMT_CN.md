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

**最初四种双级方案都没有恢复 BF16 的背面视角。** [双级方案单独对比](media/garden-dual-only.mp4)从左到右为 BF16、无 HMT、全层 HMT、仅 V、V 与输出投影。四种双级配置均使用 W4A4，种子为 42。

![BF16 与四种双级 W4A4 方案](media/garden-dual-only.webp)

[三栏同步视频](media/garden-bf16-all-vo.mp4)从左到右为 BF16、标准 MXFP4 全层 HMT、标准 MXFP4 仅高噪声 V 与输出投影 HMT。下图依次为第 1、17、33 帧。中列与右列的 PSNR 只差 0.026 dB，猫的朝向却不同。原始标准 W4A4 不加 HMT 也保留了背向镜头的姿态。这里比较的是不同配置分别生成的结果。

![BF16 与两种 HMT 范围下的花园猫朝向](media/orientation.jpg)

### 花园猫首帧对齐

固定花园猫提示词、生成种子 42、原始 30 步采样和 33 帧视频。首帧取 VAE 解码后、视频压缩前的第一张图。朝向由人工检查。PSNR 单位为 dB。

| 配置 | 第 10 步 latent NMSE | 首帧 PSNR | 视频 PSNR | 首帧朝向 |
|---|---:|---:|---:|---|
| 双级 | 0.006810 | 12.52 | 13.31 | 正面 |
| 双级 HMT | 0.003420 | 14.29 | 15.75 | 正面 |
| 前 1 步 BF16，后续双级 HMT | 0.001487 | 17.13 | 17.89 | 背面 |
| 前 3 步 BF16，后续双级 HMT | 0.000925 | 17.22 | 18.96 | 背面 |
| 双级 HMT，符号种子 1 | 0.002561 | 15.75 | 16.01 | 背面 |
| 双级 HMT，符号种子 2 | 0.003224 | 16.16 | 16.31 | 正面 |

只将第 1 个去噪步的正负分支保留为 BF16，就恢复了背向镜头的姿态。相对全程双级 HMT，首帧提高 2.84 dB。前 3 步保留 BF16 后，首帧再提高 0.10 dB，整段视频再提高 1.08 dB。两组在第 17 和 33 帧仍然背向镜头。花丛、尾巴和步态与参考仍有差异。两组均需在推理时使用 BF16 权重。

全程双级的另一组实验在高噪声专家每个线性层的输入通道上生成固定的随机 ±1 符号。权重与激活在 HMT 前乘相同的符号，低噪声专家保持原始 HMT。符号种子独立于视频种子。未量化时，配对变换保持线性运算结果。量化后，不同的符号会改变舍入误差。这里仅评估一个提示词和一个生成种子。

**全程双级 W4A4 在符号种子 1 下恢复了背影**，第 17 和 33 帧也保持了朝向。符号种子 2 的首帧 PSNR 更高，但猫面向镜头。不能仅靠 PSNR 选择变换。符号种子 3 首次运行中断，补跑结果见下节。视频从左至右为 BF16、双级、双级 HMT、符号种子 1、首步 BF16 后切换双级 HMT。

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

### 首步 CFG 能否预测首帧朝向？

在生成种子 42 上，用 BF16 首步 CFG 输出给 6 组全程双级 W4A4 排序。只改变高噪声专家 HMT 的符号种子（3 至 8）。种子 1、2 已看过成片，仅用于复核。复用原 30 步调度器的第 1 步（t=999）。整体指标计算完整 CFG 输出的 NMSE，空间指标对第一个时间切片做 4×4 平均池化后计算 NMSE。筛选需要 BF16 参考，选定后推理全程使用双级 W4A4。

两个指标均选出符号种子 7（整体 0.01126，空间 0.00846），因此无法区分两种排序方法。种子 3 作为固定对照。生成种子 44 沿用符号种子 7，不重新筛选。44 的 BF16 猫头朝向镜头，42 则背向镜头。

| 生成种子 | 符号种子 | 第 10 步 latent NMSE | 首帧 PSNR (dB) | 视频 PSNR (dB) |
|---|---|---:|---:|---:|
| 42 | unsigned | 0.003420 | 14.29 | 15.75 |
| 42 | 7 | 0.001786 | 16.89 | 17.40 |
| 42 | 3 | 0.005976 | 12.49 | 13.56 |
| 44 | unsigned | 0.001701 | 16.13 | 16.92 |
| 44 | 7 | 0.005869 | 11.96 | 13.36 |

生成种子 42 上，原始 HMT 和符号种子 3 都是正面。符号种子 7 在第 1、17、33 帧都恢复了背面。与原始 HMT 相比，首帧提高 2.60 dB，整段提高 1.65 dB。尾巴和背景仍有差异。生成种子 44 上，原始 HMT 保留了正面。换用符号种子 7 后，首帧和整段分别下降 4.17 和 3.56 dB。符号种子 7 仍生成背影，与 BF16 朝向相反。只用一个样本的首步误差选符号，未能跨种子稳定保留朝向。

下图从左到右为第 1、17、33 帧。视频上排为生成种子 42，下排为 44，各排依次为 BF16、原始 HMT、符号种子 7。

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
