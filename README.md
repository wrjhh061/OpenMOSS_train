# OpenMOSS Research Training

本仓库整理了 PyTorch 基础与 AI Infra 入门两组科研训练实验。Notebook 是主要实验载体：代码、实验设计、指标与运行输出可以在 GitHub 中直接阅读；数据、实验报告和性能分析产物则分别存放，避免与代码混杂。

完整中文实验报告：[reports/experiment_report.md](reports/experiment_report.md)。该版本使用标准 Markdown 与独立图片，便于导入或复制到飞书文档。

## 实验目录

### PyTorch 基本练习

| 实验 | 内容 | Notebook |
| --- | --- | --- |
| Task 1 | 手写 BoW/N-gram 线性文本分类器，比较学习率与损失函数 | [01_bow_text_classification.ipynb](notebooks/pytorch_basics/01_bow_text_classification.ipynb) |
| Task 2 | CNN 文本分类，并对照 GloVe、RNN 与 Transformer | [02_neural_text_classification.ipynb](notebooks/pytorch_basics/02_neural_text_classification.ipynb) |
| Task 3a | Encoder-Decoder Transformer 多位数加法；分析位数布局泛化与进位难度 | [03a_transformer_addition.ipynb](notebooks/pytorch_basics/03a_transformer_addition.ipynb) |
| Task 3b | 字符/词级 tokenizer，以及 Decoder-only 与 Encoder-Decoder 语言模型 | [03b_transformer_language_model.ipynb](notebooks/pytorch_basics/03b_transformer_language_model.ipynb) |

### AI Infra 入门练习

| 实验 | 内容 | Notebook | 分析产物 |
| --- | --- | --- | --- |
| Task 1 | 简化 LLM 的端到端计时、模块 microbenchmark、Profiler 与训练/推理对照 | [01_llm_profiling.ipynb](notebooks/ai_infra/01_llm_profiling.ipynb) | [Profiler trace](artifacts/profiler/task1_complete_llm_trace.json) |
| Task 2 | scalar 与 `float4` CUDA reduction 的正确性、延迟和有效带宽 | [02_vectorized_reduction.ipynb](notebooks/ai_infra/02_vectorized_reduction.ipynb) | 运行输出见 Notebook 与实验报告 |
| Task 3 | naive/tiled CUDA Matmul 与 `torch.matmul` 的正确性和性能比较 | [03_cuda_matmul.ipynb](notebooks/ai_infra/03_cuda_matmul.ipynb) | 运行输出见 Notebook 与实验报告 |


## 仓库结构

```text
.
├── notebooks/
│   ├── ai_infra/
│   └── pytorch_basics/
├── data/
│   ├── language_model/
│   └── sentiment/
├── artifacts/
│   └── profiler/
├── reports/
│   ├── experiment_report.md
│   └── figures/
├── requirements.txt
└── README.md
```

## 环境

- Python 3.10+
- PyTorch 2.x
- JupyterLab、NumPy、pandas、Matplotlib、scikit-learn、Ninja
- NVIDIA GPU 与可用的 CUDA Toolkit（AI Infra 的 CUDA Extension 实验必需）

请先根据本机 CUDA 版本安装匹配的 PyTorch，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 没有固定 PyTorch wheel，避免在不同 CUDA 环境中安装不兼容版本。本仓库整理过程中未自动安装依赖。

## 运行

从仓库根目录启动：

```bash
jupyter lab
```

Notebook 支持从仓库根目录或各自所在目录运行。PyTorch 练习可以使用 CPU，但完整实验耗时较长；AI Infra 的三个实验需要 CUDA，并会在首次运行时编译 PyTorch C++/CUDA Extension。

7 份 Notebook 已在本报告所列环境中完整执行并写回输出；报告中的指标与图表均来自当前 Notebook。换用其他硬件或依赖版本时，建议重新运行并同时更新环境记录。

## 可选 GloVe 数据

`glove.6B.100d.txt` 约 347 MB，不纳入 Git。若要运行 Task 2 的预训练词向量实验，请从 [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) 获取文件，并放到：

```text
data/embeddings/glove.6B.100d.txt
```

缺失时，Notebook 会明确提示并跳过 GloVe 实验，不影响其他实验。

## 可复现性

- 数据划分与模型初始化使用固定随机种子。
- 词表只在训练集上构建。
- 超参数和架构只依据验证集选择，测试集用于最佳 checkpoint 的一次性最终评估。
- CUDA 延迟测试包含预热与同步；Profiler 用于定位热点，不直接替代延迟测量。
- 性能数字依赖 GPU、CUDA 与 PyTorch 版本，复现实验时应同时记录环境。
