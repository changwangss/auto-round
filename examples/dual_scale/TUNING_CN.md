# Qwen3-32B 双级 MXFP4 W4A4 的 1% 精度目标

[实验计划](README_CN.md) · [English](TUNING.md) · [评测协议](W4A4_CN.md) · [AWQ 校准](AWQ_CN.md)

双级 128 + AWQ + AutoRound 四项平均为 **83.74%**，BF16 为 84.57%。绝对损失 0.83 个百分点，相对损失 0.979%。按四项平均计算，两项指标均达标。MMLU 单项相对损失仍有 1.84%。

| 方案 | HellaSwag | PIQA | MMLU | GSM8K | 平均 | 绝对损失（百分点） | 相对损失 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 82.63% | 81.99% | 80.77% | 92.87% | 84.57% | 0.00 | 0.000% |
| MXFP4 | 80.39% | 79.92% | 76.55% | 90.22% | 81.77% | 2.80 | 3.306% |
| Dual 128 | 81.16% | 80.03% | 78.54% | 91.36% | 82.77% | 1.79 | 2.122% |
| MXFP4 + AWQ | 81.02% | 80.52% | 77.96% | 87.11% | 81.65% | 2.91 | 3.446% |
| Dual 128 + AWQ | 81.64% | 80.90% | 79.18% | 91.81% | 83.38% | 1.19 | 1.401% |
| Dual 128 + AutoRound | 81.15% | 80.63% | 79.13% | 91.66% | 83.14% | 1.42 | 1.684% |
| Dual 128 + AWQ + AutoRound | 81.88% | 81.23% | 79.28% | 92.57% | 83.74% | 0.83 | 0.979% |
| Dual 128 + Selective HMT | 81.26% | 79.65% | 79.24% | 93.25% | 83.35% | 1.22 | 1.438% |

相对损失按 1 − 量化平均分 / BF16 平均分计算。HellaSwag 和 PIQA 用 acc_norm，MMLU 按题数加权，GSM8K 用严格匹配。四项等权，差值均基于未舍入得分。对 27,241 道题逐项检查了题目、提示和答案哈希。[题数和得分](qwen32_tune_tasks.csv) · [逐题胜负](qwen32_tune_pairs.csv)

## 结果如何解读

- 双级 128 单用 AutoRound 的平均分变化为 +0.37 个百分点。先做 AWQ 再加 AutoRound，相对单用 AWQ 提高 0.36 个百分点。四项分别净多答对 24、6、15、10 道题。没有同条件的标准 MXFP4 + AutoRound 结果，无法把组合收益单独归因于双级格式。
- 双级 128 + AWQ + AutoRound 的相对损失依次为 0.916%、0.929%、1.843%、0.327%。MMLU 相比 BF16 净少答对 209 题。其他三项分别少 76、14、4 题。
- Selective HMT 比未旋转的双级 128 高 0.58 个百分点。GSM8K 严格匹配比 BF16 高 0.38 个百分点，宽松提取则低 0.53 个百分点。PIQA 比未旋转低 0.38 个百分点。

## 达标余量

四项平均的相对门槛为 83.7217%，组合方案得分 83.7399%，余量只有 0.0181 个百分点。若 GSM8K 其余答案不变，少答对 1 题就会跌破门槛。若先算各任务相对损失再平均，结果为 1.004%。若改用 GSM8K 宽松提取，组合方案和 BF16 的四项平均分别为 83.40% 和 84.42%，相对损失 1.205%。[GSM8K 统计](qwen32_tune_gsm.csv)

在各任务内部按题配对重采样 50,000 次（种子 42），组合方案相对 BF16 的平均绝对损失 95% bootstrap 区间为 [0.37, 1.29] 个百分点。该区间只反映题目抽样波动。单次结果尚不足以证明能稳定达标。

## 方法

所有方案都对 64 个解码层的 448 个线性投影使用 W4A4，包括未旋转的投影。双级方案权重和激活均按 K 维每 128 个值共享一个 FP32 scale，内层每 32 个值共享一个 E8M0 scale。沿用基线的嵌入层、归一化和输出头精度。反量化后做 BF16 矩阵乘法，未测硬件性能。

[AutoRound 适配](qwen_round.py)使用 AutoRound 的 SignSGD 和逐块输出 MSE。每个块输入和目标均由原始 BF16 模型提供。固定两级 scale，在 E2M1 码本索引上学习舍入偏移，动态激活量化采用直通估计。沿用 AWQ 的 128 条 Pile-10k 文本，每条 512 token。每次从前 112 条抽 4 条，更新 40 次，初始学习率 0.01，线性衰减。每 10 步在最后 16 条上比较一次，保留包括初始点在内的最优权重。此前 AWQ 搜索用过全部 128 条。两组的块输出 MSE 降幅中位数分别为 7.16% 和 5.52%。[逐层记录](qwen32_tune_blocks.csv)

[Selective HMT](qwen_tasks.py) 复用 AWQ 采集的 2,048 个位置，对权重和输入同时应用归一化的 128 阶 Hadamard 变换。仅当投影输出相对 BF16 的 MSE 降低时保留旋转。选中 64 组 QKV、53 组 gate/up 和 54 组 down。未采集 o_proj 输入，全部 o_proj 保留原始 W4A4。[选择记录](qwen32_tune_hmt.csv)

## 复现

使用基线环境，QWEN32 指向本地 BF16 模型。已有同一批校准数据及双级 128 系数时可跳过前两条 Python 命令。每组舍入结果为反量化后的 BF16 权重，约占 63 GB。

```bash
export PYTHONPATH="$PWD"
dir=examples/dual_scale
python "$dir/qwen_awq.py" "$QWEN32" collect --folder awq32
python "$dir/qwen_awq.py" "$QWEN32" dual --folder awq32
python "$dir/qwen_round.py" "$QWEN32" ar128
python "$dir/qwen_round.py" "$QWEN32" awq_ar128 --awq awq32
for run in ar128 awq_ar128; do
    python "$dir/qwen_tasks.py" "$QWEN32" dual_dual --rounded "$run"
done
python "$dir/qwen_tasks.py" "$QWEN32" dual_dual --selective-hmt awq32
```
