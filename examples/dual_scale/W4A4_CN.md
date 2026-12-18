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

## Qwen3-32B 语言建模

沿用上面的 WikiText-2 评测协议，对 64 个解码层的 448 个线性投影做无校准量化，未使用 HMT。BF16 困惑度为 7.6099。下表以各模型标准 MXFP4 W4A4 的困惑度为分母，降幅按未舍入数值计算。[32B 数据](qwen32_ppl.csv)

| 模型 | 标准 W/A | 仅 A 双级 | 仅 W 双级 | W/A 均双级 | 仅 A 双级降幅 | W/A 均双级降幅 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 10.9950 | **10.4768** | 11.0844 | 10.5620 | 4.71% | 3.94% |
| Qwen3-32B | 8.4557 | **8.1979** | 8.5350 | 8.2844 | 3.05% | 2.03% |

两个尺寸都以标准权重配双级激活最优。32B 在固定标准激活时改用双级权重，困惑度上升 0.0793。固定双级激活时也上升 0.0864。

### 激活范围利用率

从第一条 BF16 序列每隔 16 个 token 取一个位置，覆盖全部 64 层。Q/K/V 和 gate/up 共享的输入各计一次。对每个非零的 32 值块，标准格式利用率定义为块最大绝对值除以 6 倍 E8M0 scale。共 11,272,192 个块，平均利用率 72.35%，其中 31.56% 的利用率低于 62.5%。

对相同的 BF16 输入分别量化后，以总误差平方和除以总输入能量，得到标准和双级的 NMSE 分别为 0.01422 和 0.00402。FFN 下投影输入的 NMSE 降幅最大，达到 82.31%。单条序列的局部误差不能直接解释整套语料的 PPL 降幅。[分投影统计](qwen32_activation.csv)

## Qwen3-32B 下游任务

准确率单位为百分比。HellaSwag 和 PIQA 使用长度归一化准确率，MMLU 按 57 个学科的题数加权，GSM8K 使用严格匹配。前三项为 0-shot，GSM8K 为 5-shot。 [CSV](qwen32_tasks.csv)

| W | A | HellaSwag (10,042) | PIQA (1,838) | MMLU (14,042) | GSM8K (1,319) |
|---|---|---:|---:|---:|---:|
| MXFP4 | MXFP4 | 80.39 | 79.92 | 76.55 | 90.22 |
| 双级 | 双级 | 81.16 | 80.03 | 78.54 | 91.36 |
| BF16 | BF16 | 82.63 | 81.99 | 80.77 | 92.87 |
| MXFP4 | 双级 | 81.17 | 80.52 | 78.08 | 91.05 |

**权重和激活都用双级时，MMLU 提升最大。** 对比标准 MXFP4 W4A4，997 题从错变对，717 题从对变错，净多答对 280 题（+1.99 个百分点），仍比 BF16 低 2.23 个百分点。HellaSwag 和 GSM8K 分别净多答对 77 和 15 题。PIQA 仅净多答对 2 题，原始准确率还略低于标准版。各组按题核对了提示词和目标答案。差值基于未舍入的单次运行结果。

仅激活双级是消融对照。HellaSwag 上它比全双级多答对 1 题，GSM8K 少答对 4 题。

补充指标见[逐项计数](qwen32_extra.csv)。

| W | A | HellaSwag acc | PIQA acc | GSM8K flexible |
|---|---|---:|---:|---:|
| MXFP4 | MXFP4 | 61.78 | 79.16 | 88.86 |
| 双级 | 双级 | 62.56 | 79.11 | 90.14 |
| BF16 | BF16 | 63.86 | 81.18 | 92.27 |
| MXFP4 | 双级 | 62.27 | 78.29 | 89.46 |

评测参考 [run_benchmark.sh](https://github.com/intel/neural-compressor/blob/3abc49108350b4c440e9c043650c26bf97bf2ad7/examples/pytorch/llm/qwen/run_benchmark.sh) / [run_lm_eval.sh](https://github.com/intel/neural-compressor/blob/3abc49108350b4c440e9c043650c26bf97bf2ad7/benchmark/lm_eval/run_lm_eval.sh)。[复现脚本](qwen_tasks.py)使用 lm-eval 0.4.13、vLLM 0.29.0、TP=1、随机种子 42、BOS、8192 上下文上限和 2048 生成上限。关闭前缀缓存，不套聊天模板。为支持动态量化模拟，使用 eager 模式、FlashAttention、90% 显存预算，禁用 FlashInfer 采样。四种配置使用相同后端。量化后反量化到 BF16 做矩阵乘法，结果只评估精度。

QWEN32 指向本地[Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) 模型目录。

```bash
export PYTHONPATH="$PWD"
script=examples/dual_scale/qwen_tasks.py
for pair in bf16_bf16 mx_mx mx_dual dual_dual; do
    python "$script" "$QWEN32" "$pair" --output qwen32-results
done
```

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
