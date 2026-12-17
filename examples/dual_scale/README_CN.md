# Wan2.2 文生视频实验 · 双级 MXFP4

[English](README.md) · [消融结果](ablation.csv) · [逐步指标](steps.csv) · [各层指标](blocks.csv)

## 1. 跑了什么

### 先测权重重建误差

我们先在 [Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) 的[第一层注意力查询投影](results.csv)上比较两种量化方式。
普通 MXFP4 每 32 个 E2M1 权重共享一个 E8M0 scale。Dual 128 沿 K 维每 128 个权重再共享一个 FP32 scale。两者都搜索 E8M0 指数。

单层权重误差下降后，我们把比较扩展到[两个专家各 400 个 Linear 层](wan_results.csv)。
权重 NMSE 是重建误差平方和除以原始 BF16 权重平方和，越低越好。

| 测量范围 | MXFP4 NMSE | Dual 128 NMSE | 相对降幅 |
|---|---:|---:|---:|
| 高噪声专家首个 block 的 `attn1.to_q` | 0.011964 | 0.009765 | **18.4%** |
| 高噪声专家 · 400 层 | 0.012449 | 0.010103 | **18.9%** |
| 低噪声专家 · 400 层 | 0.012245 | 0.009945 | **18.8%** |

### 再测生成视频

**两个专家的权重误差都降低了约 19%，生成视频也会更接近 BF16 吗？**
我们先用花园猫比较 BF16、MXFP4 和 Dual 128，再用拳击猫复测。每个场景内固定初始噪声和文本嵌入，在 B200 上用 BF16 计算。

[![花园猫 · 从左到右为 BF16、MXFP4、Dual Scale 128](media/garden-three.webp)](media/garden-three.mp4)

**花园猫 · 从左到右为 BF16、MXFP4、Dual Scale 128** · [观看 MP4 · 16 fps](media/garden-three.mp4)

| 场景 | 分辨率 | 帧数 | 高噪声 / 低噪声步数 |
|---|---|---:|---:|
| 花园猫 | 832 × 480 | 33 | 10 / 20 |
| 拳击猫（模型页示例） | 1280 × 720 | 81 | 13 / 27 |

两组均用 seed 42、guidance 4/3、16 fps。PSNR 按编码前的像素计算，越高表示越接近本组 BF16 视频。

## 2. 实验结果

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

## 3. 权重误差降了，为什么 PSNR 反而会降？

从普通 MXFP4（B）换到 Dual 128（C），花园猫的 PSNR 从 15.62 降到 13.39 dB。看第 17 帧，A、B 的猫背向镜头，C 的猫面向镜头。即使毛发依然清晰，朝向改变也会造成大面积像素差异。

![花园猫第 17 帧，C 和 E 的猫都面向镜头](media/garden-frame.png)

拳击猫的 PSNR 则提高了 0.37 dB。看第 41 帧蓝方猫的站姿和头盔，A/D、B/F、C/E 各自更相似。每一列都用了相同的高噪声专家。

![拳击猫第 41 帧，同一列使用相同精度的高噪声专家](media/boxing-frame.png)

## 4. 去噪轨迹从哪里开始分化？

**每次只换一个专家。** 从 C 出发，把高噪声专家恢复为 BF16（D），两组 PSNR 都提高约 13 dB。
只恢复低噪声专家（E），两组变化都不到 0.13 dB。

**固定输入，再对比独立生成。** 每一步先给两种量化模型输入相同的 BF16 latent，比较引导后的预测误差。再让各模型沿自己的轨迹去噪，比较最终 latent。
归一化均方误差（NMSE）越低越好。

| 场景 | 固定 BF16 输入，平均预测 NMSE · B → C | 独立生成，最终 latent NMSE · B → C |
|---|---:|---:|
| 花园猫 | 0.01395 → **0.01156** | **0.326** → 0.510 |
| 拳击猫 | 0.02316 → **0.01738** | 0.829 → **0.751** |

花园猫第 1 步，Dual 的预测误差已经更高（0.0255 对 0.0114）。到第 6 步，Dual 在相同输入上误差更小，沿自己的轨迹运行时误差却更大。
拳击猫第 1 步则是 Dual 误差更小（0.102 对 0.245）。图中阴影标出高噪声阶段。

![花园猫的预测、latent 与各层输出误差](media/garden-trace.png)

![拳击猫的预测、latent 与各层输出误差](media/boxing-trace.png)

## 5. 结论

这两个样本里，**D 是最接近 BF16 的量化方案**。如果两个专家都要用 FP4，建议把早期去噪步的误差和平均权重误差一起评估。
每个提示词只跑了一个种子，无法据此给整体画质排名。本实验未测原生 FP4 速度。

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
