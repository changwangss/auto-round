# 双级 MXFP4 参考实现

这个实验用 BF16 做计算，比较权重量化后的重建误差。代码使用独立的 Python 接口，尚未注册成 AutoRound scheme。
建议先读 [quantize 和 Packed.decode](../../auto_round/data_type/dual_scale.py)，
再读 [decode_hif4、decode_hif8 和 convert](../../auto_round/data_type/hifloat.py)。

对于 W[N,K]，沿 K 每 32 个连续元素共享一个 E8M0 字节。重建公式为 FP32 一级 scale × 2^(E8M0 字节值 − 127) × E2M1。
每字节保存两个元素，偶数位置放在低四位。group 为 0 时关闭一级 scale，-1 表示每张量共享，正数必须是 32 的整数倍且整除 K。
search 为 0 时用组内绝对最大值除以 6 初始化一级 scale，二级指数向上取整。
开启搜索后额外尝试小一级的指数，并在 [1,2) 内按对数等距搜索指定数量的一级 scale，以平方误差选优。
Wan 的 --export 可将每个选中的权重单独写成实验性 safetensors 文件，使用 Packed.load(path).decode() 重建，其余参数继续用原模型。

## 从仓库根目录复现

安装项目、Diffusers、imageio[ffmpeg] 和 Pillow，将 MODEL 指向本地 Wan2.2-T2V-A14B-Diffusers 目录。单卡需能容纳完整模型。

```bash
export PYTHONPATH="$PWD"
python examples/dual_scale/layer.py "$MODEL"
for mode in bf16 mx dual; do
    python examples/dual_scale/wan.py "$MODEL" results "$mode" --group 128
done
python examples/dual_scale/compare.py results
python examples/dual_scale/convert.py input.safetensors output.safetensors --group 64
```

只量化两个专家的 Transformer blocks 内的 Linear 权重。固定种子 42，832×480，33 帧，16 fps，30 步，guidance 4/3。
对比脚本使用视频编码前的 RGB 像素。单个样本与 BF16 的像素相似度无法代表整体视频质量。

## HiFloat 输入约定

每个 safetensors 文件包含一个矩阵。[HiF8](https://arxiv.org/abs/2409.16626) 使用默认 dot 前缀和 uint8 data[N,K]。
[HiF4](https://arxiv.org/abs/2602.11287) 令 G=K/64，提供 uint8 的 data[N,32G]、e6m2[N,G]、e1_8[N,G] 和 e1_16[N,2G]。
序号小的元素放低位。真实设备的布局与外部缩放需先适配到这一约定，尚未验证厂商原生 checkpoint。
group 为 64 时，解码的 E6M2 参与候选，设 --search 0 可固定复用。
可选 activations[...,K] 用每个输入通道的均方值加权误差，属于对角近似校准，未训练舍入参数。
--group 0 输出普通 MXFP4，--target-format e4m3 或 e5m2 输出 MXFP8。量化前拒绝非有限值。

查看[实测结果](results.csv)。

## NVIDIA B200 上的 Wan T2V 单样本实验

[完整结果](wan_results.csv) 使用 wan.py 内的提示词。每个专家分别统计 400 层 Linear 的误差平方和除以原权重平方和，
统计前将重建权重转回 BF16。与普通 MXFP4 相比，group 128 使两个专家的 NMSE 分别降低 18.9% 和 18.8%。
在编码前的 [0,1] RGB 帧上，与 BF16 的 MAE 从 0.1162 升至 0.1521，PSNR 从 15.62 降至 13.39 dB。
第 17 帧里双级版本的猫面向镜头，其他两版背向镜头。构图已改变，单个种子的结果不足以给画质排名。本次没有测原生 FP4 性能。
