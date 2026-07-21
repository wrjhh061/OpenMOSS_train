"""Build the consolidated charts used by reports/experiment_report.md.

Values are taken from the executed notebook outputs in this repository.
Run from the repository root with the project Python environment.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path("reports/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / name, dpi=160, bbox_inches="tight")
    plt.close()


# AI Infra Task 1: end-to-end simplified LLM profile.
sequence_lengths = np.array([128, 512, 1024])
latency_ms = np.array([1.371, 1.502, 2.344])
peak_memory_mib = np.array([2.4, 9.5, 19.0])
throughput = np.array([93_331, 340_981, 436_827])

figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
left = axes[0]
right = left.twinx()
left.plot(sequence_lengths, latency_ms, marker="o", color="#1f77b4", label="Latency")
right.plot(sequence_lengths, peak_memory_mib, marker="s", color="#ff7f0e", label="Peak memory")
left.set_xlabel("Sequence length")
left.set_ylabel("Median latency (ms)", color="#1f77b4")
right.set_ylabel("Extra peak memory (MiB)", color="#ff7f0e")
left.grid(alpha=0.3)
axes[1].plot(sequence_lengths, throughput / 1000, marker="o", color="#2ca02c")
axes[1].set_xlabel("Sequence length")
axes[1].set_ylabel("Throughput (k token/s)")
axes[1].set_title("GPU utilization improves with sequence length")
axes[1].grid(alpha=0.3)
figure.suptitle("Simplified LLM End-to-end Profile")
save("ai_llm_profile_summary.png")


# AI Infra Task 2: reduction latency and vectorization speedup.
sizes = np.array([1_024, 65_536, 1_048_576, 16_777_216, 67_108_864])
torch_ms = np.array([0.0194, 0.0195, 0.0201, 0.2061, 0.7655])
scalar_ms = np.array([0.0312, 0.0261, 0.0274, 0.2052, 0.7478])
float4_ms = np.array([0.0283, 0.0258, 0.0259, 0.2043, 0.7450])
speedup = np.array([1.103, 1.012, 1.057, 1.005, 1.004])

figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for values, label in [(torch_ms, "torch.sum"), (scalar_ms, "scalar"), (float4_ms, "float4")]:
    axes[0].plot(sizes, values, marker="o", label=label)
axes[0].set_xscale("log", base=2)
axes[0].set_yscale("log")
axes[0].set_xlabel("Number of FP32 elements")
axes[0].set_ylabel("Median latency (ms)")
axes[0].set_title("Reduction latency")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].plot(sizes, speedup, marker="o", color="#9467bd")
axes[1].axhline(1.0, color="black", linewidth=1, linestyle="--")
axes[1].set_xscale("log", base=2)
axes[1].set_ylim(0.99, 1.12)
axes[1].set_xlabel("Number of FP32 elements")
axes[1].set_ylabel("float4 speedup over scalar")
axes[1].set_title("Vectorization benefit is size-dependent")
axes[1].grid(alpha=0.3)
figure.suptitle("CUDA Reduction Benchmark")
save("ai_reduction_summary.png")


# AI Infra Task 3: matmul throughput and non-square gap.
matrix_sizes = np.array([256, 512, 1024, 2048])
cublas_tflops = np.array([1.284, 6.856, 9.199, 9.954])
naive_tflops = np.array([0.858, 1.009, 0.978, 1.027])
tiled_tflops = np.array([1.163, 1.426, 1.512, 1.399])
token_counts = np.array([128, 512, 1024])
non_square_gap = np.array([4.96, 5.44, 7.40])

figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for values, label in [
    (cublas_tflops, "cuBLAS"),
    (naive_tflops, "AI-naive"),
    (tiled_tflops, "AI-tiled16"),
]:
    axes[0].plot(matrix_sizes, values, marker="o", label=label)
axes[0].set_xlabel("Square matrix size")
axes[0].set_ylabel("TFLOPS")
axes[0].set_title("Square FP32 matmul")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].bar(token_counts.astype(str), non_square_gap, color="#d62728")
axes[1].set_xlabel("Token dimension M (K=768, N=3072)")
axes[1].set_ylabel("Tiled latency / cuBLAS latency")
axes[1].set_title("LLM-shaped matmul performance gap")
axes[1].grid(axis="y", alpha=0.3)
figure.suptitle("Generated CUDA Matmul vs cuBLAS")
save("ai_matmul_summary.png")


# PyTorch Task 2: best validation result at each tuning stage.
tuning_stages = ["Baseline", "LR", "Loss", "Kernel", "Filters", "Optimizer", "GloVe\nfinetune"]
tuning_validation = np.array([42.85, 44.67, 44.61, 45.13, 45.84, 46.72, 48.59])
colors = ["#7f7f7f"] * 6 + ["#2ca02c"]
plt.figure(figsize=(9, 3.8))
bars = plt.bar(tuning_stages, tuning_validation, color=colors)
plt.ylim(40, 50)
plt.ylabel("Best validation accuracy (%)")
plt.title("CNN Text Classification: Sequential Tuning Summary")
plt.grid(axis="y", alpha=0.3)
for bar, value in zip(bars, tuning_validation):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.15, f"{value:.2f}", ha="center", fontsize=8)
save("task2_tuning_summary.png")


# PyTorch Task 3a: IID versus distribution-shift exact match.
splits = ["Standard\nIID", "Aligned\nIID", "Aligned\n5+5", "Aligned\n6+3", "Aligned\n6+6"]
exact_match = np.array([0.0, 99.5, 0.3, 0.0, 0.0])
colors = ["#7f7f7f", "#2ca02c", "#d62728", "#d62728", "#d62728"]
plt.figure(figsize=(7.5, 3.8))
bars = plt.bar(splits, exact_match, color=colors)
plt.ylabel("Exact-match accuracy (%)")
plt.title("Addition: In-distribution Fit vs Out-of-distribution Generalization")
plt.ylim(0, 105)
plt.grid(axis="y", alpha=0.3)
for bar, value in zip(bars, exact_match):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 1.2, f"{value:.1f}", ha="center")
save("task3_addition_generalization.png")


print(f"Wrote consolidated report charts to {OUTPUT}")
