# OpenMOSS 科研训练实验报告

## 摘要

本次训练包含 PyTorch 基础与 AI Infra 两部分。PyTorch 部分从手写线性分类器出发，依次完成 CNN/RNN/Transformer 文本分类、多位数加法和语言模型；AI Infra 部分完成简化 LLM Profiling、CUDA Reduction 向量化和 CUDA Matmul 优化实验。

主要结果如下：

- 手写文本分类中，BoW 与 N-gram 的测试准确率都约为 46.4%，N-gram 只在验证集上有小幅提升；交叉熵明显优于 MSE。
- 深度文本分类中，GloVe 微调 CNN 的验证/测试准确率达到 48.59%/48.44%，优于冻结 GloVe；在相同简单分词与随机初始化条件下，CNN 优于普通 RNN 和小型 Transformer。
- 标准表示的多位数加法 Transformer exact-match 为 0%；使用列对齐输入和逆序答案并扩大训练覆盖后，同分布验证准确率达到 99.5%，但未见布局 `5+5` 仅为 0.3%，未见长度为 0%，说明同分布拟合不等于算法泛化。
- 字符级 Decoder-only、字符级 Encoder-Decoder、词级 Decoder-only 语言模型测试 PPL 分别为 1.050、1.009、1.013。语料高度重复，因此这些低困惑度只说明模型拟合了该教学语料，不能代表通用语言建模能力。
- CUDA Reduction 的 `float4` 在大数组上只比 scalar 快约 0.4%–5.7%；向量化减少 load 指令，但不减少传输字节数。
- Shared-memory tiled Matmul 比 naive kernel 快 1.35–1.55 倍，但在 2048 方阵上仍比 cuBLAS 慢 7.12 倍，证明可运行的生成代码与成熟高性能库之间仍有明显距离。

## 1. 实验环境与复现设置

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Linux 6.6.87.2-microsoft-standard-WSL2 |
| CPU | Intel Core i7-14650HX |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，8,151 MiB |
| GPU Driver | 610.62 |
| Python | 3.10.20 |
| PyTorch | 2.9.1+cu130 |
| CUDA Toolkit | 13.0 |

PyTorch 实验固定 Python、NumPy（使用时）与 PyTorch 随机种子。文本分类词表仅使用训练集构建；Task 2 根据验证集选择最佳 checkpoint，最后才评估测试集。CUDA 计时采用预热、同步和多次重复后的中位数。

## 2. PyTorch 基本练习

### 2.1 Task 1：手写线性文本分类

完整 Notebook：[01_bow_text_classification.ipynb](../notebooks/pytorch_basics/01_bow_text_classification.ipynb)

#### 方法

数据包含 8,528 条训练样本和 3,309 条测试样本，标签为 0–4。训练集内部按 8:2 分为训练集和验证集。模型为手写多分类线性层 `XW+b`，没有调用 `torch.nn`；Softmax、交叉熵、MSE、mini-batch 梯度下降均直接使用张量运算实现。词表上限为 6,000，以避免 N-gram 稀疏矩阵转稠密张量时占用过多内存。

#### BoW 与 N-gram

| 表示 | 验证准确率 | 测试准确率 |
| --- | ---: | ---: |
| BoW `(1,1)` | 43.96% | 46.48% |
| N-gram `(1,2)` | 45.31% | 46.39% |

![BoW 与 N-gram 验证准确率](figures/task1_bow_ngram_accuracy.png)

N-gram 的验证准确率提高约 1.35 个百分点，但测试集没有同步提升，说明额外的二元短语特征在这次划分中没有形成稳定泛化收益。两种方法都达到 6,000 个特征上限，因此这也不是一次无限词表规模的严格对照。

#### 学习率与损失函数

| 学习率 | 验证准确率 | 测试准确率 |
| ---: | ---: | ---: |
| 0.1 | 45.37% | 46.45% |
| 0.01 | 38.16% | 39.89% |
| 0.001 | 32.94% | 33.76% |

![不同学习率](figures/task1_learning_rate_accuracy.png)

在固定 20 轮训练下，较小学习率尚未充分收敛，因此 0.1 最优。这个结论依赖训练轮数；若增加 epoch，0.01 与 0.001 的表现可能继续提升。

| 损失函数 | 验证准确率 | 测试准确率 |
| --- | ---: | ---: |
| Cross Entropy | 37.93% | 40.04% |
| MSE | 34.23% | 33.97% |

![不同损失函数](figures/task1_loss_accuracy.png)

交叉熵直接最大化真实类别的对数似然，梯度更适合分类；MSE 作用于 Softmax 概率后容易在概率饱和时产生较弱梯度。本实验中交叉熵测试准确率高约 6.1 个百分点。两种 loss 的绝对数值尺度不同，不能直接用 loss 大小横向判断好坏。

### 2.2 Task 2：深度文本分类

完整 Notebook：[02_neural_text_classification.ipynb](../notebooks/pytorch_basics/02_neural_text_classification.ipynb)

#### 基线与实验协议

训练集划分为 6,822 条训练样本与 1,706 条验证样本，测试集 3,309 条。基础模型采用 100 维 Embedding、多尺寸一维卷积、全局最大池化、Dropout 和线性分类头。每组实验只依据最佳验证准确率选择 checkpoint，再评估一次测试集。

基础 CNN 最佳验证准确率为 42.85%，对应测试准确率为 43.22%。逐阶段实验得到：

| 实验维度 | 最佳设置 | 最佳验证准确率 | 对应测试准确率 |
| --- | --- | ---: | ---: |
| 学习率 | 0.01 | 44.67% | 40.71% |
| 损失函数 | MultiMarginLoss | 44.61% | 42.34% |
| 卷积核 | `[2,3,4]` | 45.13% | 42.22% |
| 卷积核数量 | 100 | 45.84% | 42.82% |
| 优化器 | Adam | 46.72% | 42.97% |

![CNN 文本分类逐阶段调参结果](figures/task2_tuning_summary.png)

逐阶段测试准确率不是单调上升的：不同实验会重新初始化模型，且验证集最优并不保证测试集同步提升。这正是保留独立测试集并报告随机种子/重复实验方差的重要原因。

#### GloVe 预训练词向量

GloVe 文件包含 400,000 个词向量，训练词表 7,100 项中匹配到 7,023 项，覆盖率 98.92%。

| Embedding 设置 | 验证准确率 | 测试准确率 |
| --- | ---: | ---: |
| GloVe 冻结 | 47.71% | 45.91% |
| GloVe 微调 | **48.59%** | **48.44%** |

![GloVe 测试准确率](figures/task2_glove_test.png)

允许微调比冻结测试准确率高约 2.54 个百分点，说明通用词向量提供了良好初始化，但仍需要适应当前五分类情感标签。

#### CNN、RNN 与 Transformer

| 模型 | 验证准确率 | 测试准确率 |
| --- | ---: | ---: |
| CNN | **43.14%** | **42.94%** |
| 普通 RNN | 33.00% | 32.25% |
| Transformer Encoder | 29.89% | 30.13% |

![不同架构测试准确率](figures/task2_architecture_test.png)

这里不能据此得出“Transformer 天生不适合文本分类”。该 Transformer 参数量小、从随机 Embedding 开始训练，并采用简单平均池化；数据量也有限。CNN 的局部 n-gram 归纳偏置更适合当前短文本与训练规模。更公平的后续实验应统一参数量、预训练方式和调参预算，并报告多随机种子均值与标准差。

### 2.3 Task 3a：Transformer 多位数加法

完整 Notebook：[03a_transformer_addition.ipynb](../notebooks/pytorch_basics/03a_transformer_addition.ipynb)

#### 标准表示基线

训练布局覆盖 `(3,3)、(3,4)、(4,3)、(3,5)、(5,3)、(4,4)`，训练/验证表达式严格去重。标准 Encoder-Decoder Transformer 使用正常顺序的操作数和答案，6,000 个训练样本、20 轮训练。

| 模型 | 最终训练 loss | 最终验证 loss | 验证 exact-match |
| --- | ---: | ---: | ---: |
| Baseline | 1.8588 | 1.8465 | 0% |
| Small | 1.9825 | 1.9675 | 0% |
| Deep | 1.9049 | 1.8864 | 0% |
| Wide | 1.9564 | 1.9345 | 0% |

单纯改变深度和宽度没有解决问题。标准自回归答案从最高位开始生成，但逐列加法首先确定最低位，表示顺序与计算依赖方向不一致。

#### 列对齐与逆序答案

拓展实验将两个操作数补齐到相同宽度后分别逆序，并让模型逆序生成答案，最后再翻转回正常表示。模型仍是原有 Encoder-Decoder Transformer；训练布局不变，训练样本扩大到 100,000，以提供更充分的数字与进位组合覆盖。

![列对齐模型训练与验证 loss](figures/task3_addition_aligned_loss.png)

![列对齐模型 exact-match](figures/task3_addition_aligned_accuracy.png)

第 10 轮验证 exact-match 达到 99.0%，第 15、17–19 轮达到 100%，第 20 轮为 99.5%。同分布验证集按进位次数分组结果如下：

| 进位次数 | 样本数 | Exact-match |
| ---: | ---: | ---: |
| 0 | 71 | 100.0% |
| 1 | 173 | 100.0% |
| 2 | 153 | 100.0% |
| 3 | 92 | 98.9% |
| 4 | 11 | 100.0% |

然而分布外结果显著下降：

| 测试分布 | Exact-match |
| --- | ---: |
| 同分布布局 | 99.5% |
| 未见布局 `5+5` | 0.3% |
| 未见长度 `6+3` | 0% |
| 未见长度 `6+6` | 0% |

![同分布拟合与分布外泛化对比](figures/task3_addition_generalization.png)

这说明模型在训练布局内部已能稳定处理进位，但没有获得可靠的组合泛化和长度外推能力。需要注意，本次干预同时改变了表示方式和数据规模，因此 99.5% 的提升不能全部归因于逆序表示；严格消融还应补做“标准表示 + 100,000 样本”和“列对齐表示 + 6,000 样本”。

### 2.4 Task 3b：Transformer 语言模型

完整 Notebook：[03b_transformer_language_model.ipynb](../notebooks/pytorch_basics/03b_transformer_language_model.ipynb)

#### 数据与模型

语料清洗后包含 5,235,949 个字符。字符级词表 33，字符窗口长度 128；词级词表实际为 149，窗口长度 64。对照模型包括：

- 字符级 Decoder-only Transformer：273,441 个参数；
- 字符级 Encoder-Decoder Transformer：675,745 个参数；
- 词级 Decoder-only Transformer：303,253 个参数。

![字符级模型验证 loss](figures/task3_lm_validation_loss.png)

#### 独立测试集结果

| 模型 | 测试 loss | 测试 PPL | BPC/近似 BPC |
| --- | ---: | ---: | ---: |
| Decoder-only，字符级 | 0.0488 | 1.050 | 0.0704 |
| Encoder-Decoder，字符级 | **0.0086** | **1.009** | **0.0124** |
| Decoder-only，词级 | 0.0132 | 1.013 | ≈0.0029 |

![词级 Decoder-only 语言模型曲线](figures/task3_lm_word_loss.png)

不同 tokenizer 的 PPL 以不同 token 为单位，不能直接比较；词级 BPC 是按测试窗口 token/字符比例得到的近似值。Encoder-Decoder 还额外看到固定长度 source 上下文、参数量更大，任务设定与 Decoder-only 不完全相同，因此其低 loss 不能简单解释为架构绝对更优。

更重要的限制是语料由少量教学句子大量重复构成，训练、验证、测试段具有高度相似模式。模型生成结果可以长距离复现语料中的句子，低 PPL 主要反映低熵和重复性，而不是开放域语言能力。后续应换成来源明确、内容多样的语料，并在跨文档划分上评估。

## 3. AI Infra 入门练习

### 3.1 简化 LLM Profiling

完整 Notebook：[01_llm_profiling.ipynb](../notebooks/ai_infra/01_llm_profiling.ipynb)

模型为 4 层 Decoder-only Transformer，hidden size 512、词表 8,192，参数量 26.22M，参数显存约 50.0 MiB，推理 dtype 为 BF16。

| 序列长度 | 端到端中位延迟 | 额外峰值显存 | 吞吐率 |
| ---: | ---: | ---: | ---: |
| 128 | 1.371 ms | 2.4 MiB | 93,331 token/s |
| 512 | 1.502 ms | 9.5 MiB | 340,981 token/s |
| 1024 | 2.344 ms | 19.0 MiB | 436,827 token/s |

![简化 LLM 延迟、显存与吞吐率](figures/ai_llm_profile_summary.png)

吞吐率随序列增长反而提高，是因为短序列没有充分利用 GPU；但单次延迟仍随序列增长。序列 1024 时，各模块局部中位延迟为 Attention 0.170 ms、LayerNorm 0.035 ms、FeedForward 0.276 ms、LMHead 0.303 ms。LayerNorm 单次开销小但会在每层重复，FFN 与 LMHead 的矩阵乘法则成为明显热点。

一次序列 128 的训练 forward + backward 为 105.996 ms，额外峰值显存 61.5 MiB。该数字来自单次训练步骤，包含激活保存、梯度计算和首次分配等成本，不能与预热后的纯推理中位数直接做严格倍数比较。

Profiler trace 位于 [`artifacts/profiler/task1_complete_llm_trace.json`](../artifacts/profiler/task1_complete_llm_trace.json)。

### 3.2 CUDA Reduction 与向量化

完整 Notebook：[02_vectorized_reduction.ipynb](../notebooks/ai_infra/02_vectorized_reduction.ipynb)

scalar 与 `float4` kernel 都采用 grid-stride loop、shared-memory block reduction 和每 block 一次 `atomicAdd`。正确性测试覆盖长度 1、3、4、7、1003、1,000,003，全部通过；非整除长度通过尾部处理保证正确。

| 元素数 | torch.sum | scalar | float4 | float4/scalar |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.0194 ms | 0.0312 ms | 0.0283 ms | 1.103× |
| 65,536 | 0.0195 ms | 0.0261 ms | 0.0258 ms | 1.012× |
| 1,048,576 | 0.0201 ms | 0.0274 ms | 0.0259 ms | 1.057× |
| 16,777,216 | 0.2061 ms | 0.2052 ms | 0.2043 ms | 1.005× |
| 67,108,864 | 0.7655 ms | 0.7478 ms | 0.7450 ms | 1.004× |

![CUDA Reduction 延迟与 float4 加速比](figures/ai_reduction_summary.png)

最大规模下 `float4` 的估算有效带宽约 360.3 GB/s。向量化在小规模上可减少 load 指令，但小数组主要受 kernel launch 等固定成本影响；大规模时 scalar 已能形成合并访存，两者都接近带宽限制，因此加速只有约 0.4%。这说明“向量化必然显著加速”不是可靠结论，必须结合指令数、访存合并与瓶颈位置验证。

### 3.3 大模型生成 CUDA Matmul

完整 Notebook：[03_cuda_matmul.ipynb](../notebooks/ai_infra/03_cuda_matmul.ipynb)

实现包含一个线程计算一个输出元素的 naive kernel，以及使用 16×16 shared-memory tile 的 tiled kernel。正确性测试覆盖非方阵和不能被 16 整除的 shape，最大绝对误差最高为 0.000153。

| 方阵规模 | cuBLAS | Naive | Tiled16 | Tiled/Naive 加速 | Tiled 相对 cuBLAS 耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.0261 ms | 0.0391 ms | 0.0289 ms | 1.35× | 1.10× |
| 512 | 0.0392 ms | 0.2662 ms | 0.1883 ms | 1.41× | 4.81× |
| 1024 | 0.2334 ms | 2.1951 ms | 1.4204 ms | 1.55× | 6.08× |
| 2048 | 1.7259 ms | 16.7296 ms | 12.2816 ms | 1.36× | 7.12× |

![生成 CUDA Matmul 与 cuBLAS 的性能对比](figures/ai_matmul_summary.png)

2048 方阵上，cuBLAS、naive、tiled16 分别达到 9.954、1.027、1.399 TFLOPS。对 LLM 风格非方阵，tiled kernel 比 cuBLAS 慢 4.96–7.40 倍。

Shared-memory tiling 通过数据复用稳定超过 naive 实现，但成熟库还包含寄存器分块、流水线、架构相关调度与 Tensor Core 等优化。大模型能够快速生成有意义的教学原型，却不能替代正确性测试、Profiler 和成熟库基线。

## 4. 综合思考

1. **表示方式可能比盲目扩大模型更重要。** 加法实验中，增深或加宽标准 Transformer 没有效果；改变输入输出的算法对齐方式后才出现明显学习信号。
2. **同分布高分不能证明学会算法。** 列对齐加法在训练布局内接近 100%，但对 `5+5` 和六位输入几乎完全失败。长度与组合外推必须单独构造测试集。
3. **预训练对小数据任务很有价值。** GloVe 微调是文本分类中的最佳方案，但冻结不如微调，说明预训练表示仍需任务适配。
4. **性能优化必须先判断瓶颈。** Reduction 已接近显存带宽上限，单纯使用 `float4` 收益有限；Matmul 则需要更深层的计算复用和硬件专用优化。
5. **指标必须结合数据和任务解释。** 重复语料上的 PPL≈1 并不表示模型拥有通用语言能力；不同 tokenizer 的 PPL 也不能直接比较。

## 5. 局限与后续工作

- 文本分类应增加多随机种子重复实验，报告均值、标准差和混淆矩阵；可进一步处理标签不平衡。
- 加法实验应补做表示方式与数据规模的正交消融，并尝试 curriculum、相对位置编码或显式 scratchpad。
- 语言模型应替换为多样且来源明确的语料，按文档而非连续字符切分，避免重复内容泄漏到不同数据段。
- CUDA Reduction 可加入 warp shuffle 与两阶段规约；Matmul 可尝试 FP16/BF16、WMMA/CUTLASS 和 Nsight Compute 分析。
- 所有 GPU 性能结果仅代表本次 RTX 5060 Laptop GPU、CUDA 13.0、PyTorch 2.9.1 环境。

## 6. 复现入口

从仓库根目录运行：

```bash
jupyter lab
```

建议按以下顺序阅读或执行：

1. `notebooks/pytorch_basics/01_bow_text_classification.ipynb`
2. `notebooks/pytorch_basics/02_neural_text_classification.ipynb`
3. `notebooks/pytorch_basics/03a_transformer_addition.ipynb`
4. `notebooks/pytorch_basics/03b_transformer_language_model.ipynb`
5. `notebooks/ai_infra/01_llm_profiling.ipynb`
6. `notebooks/ai_infra/02_vectorized_reduction.ipynb`
7. `notebooks/ai_infra/03_cuda_matmul.ipynb`

GloVe 文件仅用于本地实验，并由 `.gitignore` 排除；公开仓库不包含该 347 MB 文件。
