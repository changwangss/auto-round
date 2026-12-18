# W4A4 权重与激活的双级量化收益

[评估计划](README_CN.md) · [English](W4A4.md) · [参考实现](w4a4.py)

## Qwen3-8B 语言建模

WikiText-2 raw 测试集困惑度，越低越好。每行固定权重格式，每列固定激活格式。[完整数据](qwen_ppl.csv)

| 权重 / 激活 | BF16 | MXFP4 | 双级 128 |
|---|---:|---:|---:|
| BF16 | 9.7247 | 10.4055 | 9.9519 |
| MXFP4 | 10.1986 | 10.9950 | **10.4768** |
| 双级 128 | 10.2441 | 11.0844 | 10.5620 |

两种 4 位权重下，单独把激活从标准改成双级，困惑度都降低约 0.52。固定激活格式，只把权重改为双级，三列困惑度均略有上升。这个测试里，额外的 scale 用在激活上更有效。

测试文本按原顺序用两个换行符连接，不额外插入特殊 token。分成 146 段互不重叠的序列，每段 2,048 个 token。舍弃不足一段的尾部，每段首个 token 不计分，共评估 298,862 个预测。

## Wan2.2 视频一致性

两个专家共 800 个 Transformer block 线性层使用相同的权重和激活格式组合。沿用 [W4A16 的提示词与生成配置](W4A16_CN.md)，固定 seed 42。花园猫为 480 × 832、33 帧、30 步，拳击猫为 720 × 1280、81 帧、40 步。PSNR 衡量编码前 RGB 视频与 BF16 参考的像素一致性，CFG NMSE 衡量首步引导预测相对 BF16 的误差。

| 权重 | 激活 | 花园猫 PSNR ↑ | 拳击猫 PSNR ↑ | 花园猫 CFG NMSE ↓ | 拳击猫 CFG NMSE ↓ |
|---|---|---:|---:|---:|---:|
| MXFP4 | MXFP4 | 14.208 | 11.138 | 0.02356 | 0.24705 |
| MXFP4 | 双级 128 | 13.705 | 10.574 | 0.01955 | 0.33657 |
| 双级 128 | MXFP4 | 13.385 | 11.273 | 0.04283 | 0.14409 |
| 双级 128 | 双级 128 | 13.308 | 10.853 | 0.04891 | 0.21310 |

[原始指标](wan_w4a4.csv) · [花园猫视频](media/garden-w4a4.mp4) · [拳击猫视频](media/boxing-w4a4.mp4)

上排使用标准权重，下排使用双级权重。左列使用标准激活，右列使用双级激活。横向对比可以单独观察激活 scale 的影响。

![花园猫 W4A4 四组对比](media/garden-w4a4.webp)

![拳击猫 W4A4 四组对比](media/boxing-w4a4.webp)

在 seed 42 的四组配对中，固定权重后改用双级激活，PSNR 均下降。固定激活后改用双级权重，拳击猫的 PSNR 上升，花园猫则下降。花园猫在标准权重下切换到双级激活后，首步 CFG NMSE 从 0.02356 降至 0.01955，最终 PSNR 却降低 0.50 dB。仅看首步误差不足以预测成片一致性，两个提示词也不足以判断整体观感。

## 量化方法与复现

两种格式均使用 E2M1。权重每 32 个值比较两个相邻 E8M0 指数。双级权重额外比较每 128 个值的绝对最大值除以 6 和 8 个对数等距的一级 scale 候选。双级激活按 token 动态计算，每 128 个值的绝对最大值除以 6 作为一级 scale，标准 MXFP4 对应的系数为 1。激活的二级指数向上取整以覆盖分块最大值。全零分块保持为零。所有对照均无需校准数据，反量化后使用 BF16 计算。

实验使用 PyTorch 2.13.0、Transformers 5.14.1、Diffusers 0.40.0。Qwen3-8B 快照为 `b968826d9c46dd6066d109eabc6255188de91218`。

安装当前分支的 AutoRound、PyTorch、Transformers、PyArrow、Diffusers 和 imageio[ffmpeg]。准备 [WikiText-2 raw 测试文件](https://huggingface.co/datasets/Salesforce/wikitext/blob/main/wikitext-2-raw-v1/test-00000-of-00001.parquet)。WAN 指向包含模型卡的 Wan2.2-T2V-A14B-Diffusers 本地目录。从仓库根目录执行下列命令。

```bash
export PYTHONPATH="$PWD"
script=examples/dual_scale/w4a4.py
for w in bf16 mx dual; do
    for a in bf16 mx dual; do
        python "$script" qwen Qwen/Qwen3-8B "$w" "$a" --test test-00000-of-00001.parquet
    done
done

python "$script" wan "$WAN" bf16 bf16
for w in mx dual; do
    for a in mx dual; do
        python "$script" wan "$WAN" "$w" "$a"
    done
done
```
