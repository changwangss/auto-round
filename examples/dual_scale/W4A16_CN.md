# Wan2.2 W4A16 权重重建与去噪精度

[评估计划](README_CN.md) · [English](W4A16.md) · [消融结果](ablation.csv) · [逐步指标](steps.csv) · [各层指标](blocks.csv)

## 1. 权重量化与视频生成

### 1.1 权重重建误差

[单层实验](results.csv)选取 [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) 高噪声专家第一个 Transformer 块中的自注意力查询投影矩阵
`transformer.blocks.0.attn1.to_q.weight`。该矩阵大小为 5,120 × 5,120，负责将隐藏状态映射为所有注意力头的查询向量（Q）。

两种格式均采用 E2M1 权重，沿输入维度每 32 个连续权重共享一个 E8M0 缩放因子。
**Dual 128** 在此基础上为每 4 个相邻分块增加一个共享的 FP32 缩放因子。
两种量化方法都比较相邻的两个 E8M0 指数，选取重建误差较小的一个。

单层实验中，Dual 128 相对 MXFP4 将权重重建误差降低了 **18.4%**。随后将测量范围扩展至[每个专家的 400 个线性层](wan_results.csv)。
按专家汇总各层的重建误差平方和，再除以原始 BF16 权重的平方和，得到归一化均方误差（NMSE）。数值越低，重建精度越高。

| 测量范围 | MXFP4 NMSE | Dual 128 NMSE | 相对降幅 |
|---|---:|---:|---:|
| 高噪声专家首个 block 的 `attn1.to_q` | 0.011964 | 0.009765 | **18.4%** |
| 高噪声专家 · 400 层 | 0.012449 | 0.010103 | **18.9%** |
| 低噪声专家 · 400 层 | 0.012245 | 0.009945 | **18.8%** |

### 1.2 视频生成与评估

两个专家的权重 NMSE 均降低了约 19%。为评估这一改善能否提高生成视频与 BF16 基准的一致性，我们在两个场景中分别固定初始噪声和文本嵌入，对比三种权重配置。实验在 NVIDIA B200 上运行，权重反量化后采用 BF16 矩阵乘法。

[![花园猫 · 从左到右为 BF16、MXFP4、Dual Scale 128](media/garden-three.webp)](media/garden-three.mp4)

**花园猫 · 从左到右为 BF16、MXFP4、Dual Scale 128** · [观看 MP4 · 16 fps](media/garden-three.mp4)

| 场景 | 分辨率 | 帧数 | 高噪声 / 低噪声步数 |
|---|---|---:|---:|
| 花园猫 | 832 × 480 | 33 | 10 / 20 |
| 拳击猫（模型页示例） | 1280 × 720 | 81 | 13 / 27 |

两组实验均固定随机种子为 42，视频帧率为 16 fps。高、低噪声阶段的无分类器引导（CFG）系数分别为 4.0 和 3.0。

## 2. 专家量化精度消融实验

B、C 两组比较两种 FP4 格式，D–F 组分别调整单个专家的精度，以评估不同去噪阶段对结果的影响。
峰值信噪比（PSNR）基于编码前的 RGB 帧计算，数值越高，像素与同场景 BF16 基准越接近。

| 实验 | 高噪声专家 | 低噪声专家 | 花园猫 PSNR (dB) | 拳击猫 PSNR (dB) |
|---|---|---|---:|---:|
| A | BF16 | BF16 | 基准 | 基准 |
| B | MXFP4 | MXFP4 | 15.62 | 10.78 |
| C | Dual | Dual | 13.39 | 11.16 |
| **D** | **BF16** | **Dual** | **26.33** | **24.68** |
| E | Dual | BF16 | 13.27 | 11.15 |
| F | MXFP4 | Dual | 15.59 | 10.81 |

### 花园猫 · [查看 MP4](media/garden.mp4)

[![花园猫六组对比，上排 A–C，下排 D–F](media/garden.webp)](media/garden.mp4)

### 拳击猫 · [查看 MP4](media/boxing.mp4)

[![拳击猫六组对比，上排 A–C，下排 D–F](media/boxing.webp)](media/boxing.mp4)

## 3. 权重重建精度与视频一致性

虽然两个专家的权重误差降幅相近，两个场景的 PSNR 变化方向却不同。
花园猫场景中，Dual 128 相对 MXFP4 的 PSNR 下降了 **2.23 dB**。
第 17 帧中，A、B 组的猫背向镜头，C 组的猫面向镜头。主体朝向的变化使大部分前景像素失去了空间对应关系。

![花园猫第 17 帧，C 和 E 的猫都面向镜头](media/garden-frame.png)

拳击猫场景中，Dual 128 的 PSNR 提高了 **0.37 dB**。
第 41 帧中，采用相同高噪声专家配置的各组（A/D、B/F、C/E）在蓝方站姿和头盔外观上更为相似。

![拳击猫第 41 帧，同一列使用相同精度的高噪声专家](media/boxing-frame.png)

## 4. 去噪轨迹分析

**专家敏感性。** 固定低噪声专家为 Dual 128，将高噪声专家恢复至 BF16（C → D），花园猫和拳击猫的 PSNR 分别提高 12.95 dB 和 13.52 dB。
仅将低噪声专家恢复至 BF16（C → E）时，两个场景的 PSNR 变化均小于 0.13 dB。

**单步误差与累积误差。** 在教师强制评估中，每一步都向两个量化模型提供相同的 BF16 潜变量，计算经 CFG 引导后的预测 NMSE，再对各步取平均。
在独立去噪过程中，各模型使用自身更新的潜变量，最终与 BF16 基准的潜变量比较。

| 场景 | 固定 BF16 输入，平均预测 NMSE · B → C | 独立生成，最终 latent NMSE · B → C |
|---|---:|---:|
| 花园猫 | 0.01395 → **0.01156** | **0.326** → 0.510 |
| 拳击猫 | 0.02316 → **0.01738** | 0.829 → **0.751** |

花园猫场景中，第 1 步 Dual 128 的预测 NMSE 高于 MXFP4（0.0255 对 0.0114）。
到第 6 步，Dual 128 在共享 BF16 输入下误差更低（0.0133 对 0.0190），在独立去噪时误差仍更高（0.230 对 0.170）。
拳击猫场景中，Dual 128 的首步误差低于 MXFP4（0.102 对 0.245）。图中阴影表示高噪声阶段。

![花园猫的预测、latent 与各层输出误差](media/garden-trace.png)

![拳击猫的预测、latent 与各层输出误差](media/boxing-trace.png)

### 正负分支误差与 CFG 合成误差

在花园猫首步固定输入后，双级量化将正向和负向预测的 NMSE 分别降低 29% 和 57%，但 CFG 输出的 NMSE 升至 2.25 倍。引导强度为 4 时，合成误差等于正向误差的 4 倍减去负向误差的 3 倍，因此还取决于两个误差向量的方向。拳击猫首步的三个指标均有改善。[复现条件与对照数据](https://github.com/intel/auto-round/issues/2784)

![花园猫首步各分支与 CFG 合成后的 NMSE](media/wan-cfg.png)

## 5. 结论与局限

**在两个场景中，高噪声专家的量化精度对视频与 BF16 基准的一致性影响最大。**
Dual 128 降低了权重重建误差和共享输入下的平均预测误差，但这两项指标均无法稳定预测最终视频的 PSNR。对两个专家同时进行 FP4 校准时，建议单独评估早期去噪步的预测误差。

本实验仅覆盖两条提示词，每条使用一个随机种子。仅凭 PSNR 无法判断整体感知质量。实验未评估原生 FP4 吞吐量。

[后续实验：高噪声专家校准与 50、200 次迭代对比](EARLY_CN.md)

<details>
<summary>复现方法和指标定义</summary>

从仓库根目录运行。安装本项目、Diffusers、imageio[ffmpeg]、Pillow 和 Matplotlib。MODEL 指向本地模型目录，需包含官方 README.md。完整实验使用 8 张 GPU。

```bash
export PYTHONPATH="$PWD"
OMP_NUM_THREADS=4 python examples/dual_scale/trajectory.py "$MODEL" traces
for case in garden boxing; do
    python examples/dual_scale/analyze.py traces "$case"
    python examples/dual_scale/plot.py traces/"$case"
done
```

花园猫沿用 wan.py 的 VAE 转换方式。拳击猫直接加载 FP32 VAE，1280×720，81 帧，40 步，guidance 4/3，16 fps，使用模型自带调度器。
两组均固定 seed 42。组内共享初始噪声与文本嵌入。A–F 分别独立去噪。
TF_MX 和 TF_DUAL 用 A 每一步的真实输入分别重放 B 和 C，丢弃自身更新，因此没有独立视频和更新后的误差。

steps 表记录输入 latent、引导后的模型预测（cfg）、更新后 latent（post）相对 A 的 NMSE 与余弦相似度。
blocks 表对条件分支每个 block 的输出每隔 256 个 token 采一个，保留所有通道，包含上游层的影响。
各步误差等权平均，按调度器实际阈值分高低噪声。图中重放曲线使用 B、C 的颜色，重合时会遮挡。

仅复现[单层实验](results.csv)和花园猫三组基线可用单卡。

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
<summary>打包格式与 HiFloat 转换</summary>

这个实验用 BF16 做计算，比较权重量化后的重建误差。代码使用独立的 Python 接口，尚未注册成 AutoRound scheme。
建议先读 [quantize 和 Packed.decode](../../auto_round/data_type/dual_scale.py)，
再读 [decode_hif4、decode_hif8 和 convert](../../auto_round/data_type/hifloat.py)。

对于 W[N,K]，沿 K 每 32 个连续元素共享一个 E8M0 字节。重建公式为 FP32 一级 scale × 2^(E8M0 字节值 − 127) × E2M1。
每字节保存两个元素，偶数位置放在低四位。group 为 0 时关闭一级 scale，-1 表示每张量共享，正数必须是 32 的整数倍且整除 K。
search 为 0 时用组内绝对最大值除以 6 初始化一级 scale，二级指数向上取整。
开启搜索后额外尝试小一级的指数，并在 [1,2) 内按对数等距搜索指定数量的一级 scale，以平方误差选优。
Wan 的 --export 可将每个选中的权重单独写成实验性 safetensors 文件，使用 Packed.load(path).decode() 重建，其余参数继续用原模型。

每个 safetensors 文件包含一个矩阵。[HiF8](https://arxiv.org/abs/2409.16626) 使用默认 dot 前缀和 uint8 data[N,K]。
[HiF4](https://arxiv.org/abs/2602.11287) 令 G=K/64，提供 uint8 的 data[N,32G]、e6m2[N,G]、e1_8[N,G] 和 e1_16[N,2G]。
序号小的元素放低位。真实设备的布局与外部缩放需先适配到这一约定，尚未验证厂商原生 checkpoint。
group 为 64 时，解码的 E6M2 参与候选，设 --search 0 可固定复用。
可选 activations[...,K] 用每个输入通道的均方值加权误差，属于对角近似校准，未训练舍入参数。
--group 0 输出普通 MXFP4，--target-format e4m3 或 e5m2 输出 MXFP8。量化前拒绝非有限值。

```bash
python examples/dual_scale/convert.py input.safetensors output.safetensors --group 64
```

</details>
