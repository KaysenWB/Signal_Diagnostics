import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from augmentation.models import TACGenerator
from denoise.models import MRCT
from diagnosis.models import TransDCC
from repair.models import GANGenerator


def configure_fonts():
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "PingFang HK",
        "Hiragino Sans GB",
        "Heiti TC",
        "Songti SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def model_args(**extra):
    base = dict(
        frag_len=1024,
        feats_base=32,
        trans_layers=2,
        trans_heads=4,
        residual_layers=4,
        residual_dropout=0.1,
        l1_weight=0.1,
        num_classes=4,
        latent_dim=32,
        residual_scale=0.5,
        attn_pool_stride=4,
        model="TACGAN",
    )
    base.update(extra)
    return SimpleNamespace(**base)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def benchmark_forward(name, model, build_inputs, device, warmup=5, repeat=30):
    model = model.to(device).eval()
    inputs = build_inputs(device)

    with torch.no_grad():
        for _ in range(warmup):
            output = model(*inputs) if isinstance(inputs, tuple) else model(inputs)
            if isinstance(output, tuple):
                output = output[0]
            _ = output.detach()

        start = time.perf_counter()
        for _ in range(repeat):
            output = model(*inputs) if isinstance(inputs, tuple) else model(inputs)
            if isinstance(output, tuple):
                output = output[0]
            _ = output.detach()
        end = time.perf_counter()

    batch = inputs[0].shape[0] if isinstance(inputs, tuple) else inputs.shape[0]
    latency_ms = (end - start) * 1000.0 / repeat
    return {
        "module": name,
        "batch_size": batch,
        "latency_ms_per_batch": latency_ms,
        "latency_ms_per_sample": latency_ms / batch,
        "params_m": count_params(model) / 1_000_000.0,
        "model_size_mb": count_params(model) * 4.0 / (1024.0 * 1024.0),
    }


class MRCTWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = MRCT(model_args())

    def forward(self, x):
        y = x
        return self.net(x, y)[0]


def run():
    output_dir = PROJECT_ROOT / "analysis_outputs" / "inference_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    batch_size = 32
    signal = lambda d: torch.randn(batch_size, 1024, dtype=torch.float32, device=d)
    labels = lambda d: torch.randint(0, 4, (batch_size,), dtype=torch.long, device=d)
    noise = lambda d: torch.randn(batch_size, 32, dtype=torch.float32, device=d)

    rows = []
    rows.append(benchmark_forward("MRCT降噪模块", MRCTWrapper(), signal, device))
    rows.append(benchmark_forward("TE-GAN修复生成器", GANGenerator(model_args()), signal, device))
    rows.append(benchmark_forward("TransDCC诊断模型", TransDCC(model_args()), signal, device))
    rows.append(
        benchmark_forward(
            "TACGAN样本生成器",
            TACGenerator(model_args()),
            lambda d: (noise(d), labels(d), signal(d)),
            device,
        )
    )

    frame = pd.DataFrame(rows)
    frame["device"] = device
    frame.to_csv(output_dir / "inference_benchmark.csv", index=False)

    configure_fonts()
    ordered = frame.sort_values("latency_ms_per_sample", ascending=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    colors = ["#d6e8f7"] * len(ordered)
    if "TransDCC诊断模型" in ordered["module"].tolist():
        colors[ordered["module"].tolist().index("TransDCC诊断模型")] = "#1f77b4"
    ax.barh(np.arange(len(ordered)), ordered["latency_ms_per_sample"], color=colors, edgecolor="#2c4a65")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels(ordered["module"], fontsize=11)
    ax.set_xlabel("单样本推理时延/ms", fontsize=12)
    ax.set_title("各模块推理时延对比", fontsize=14, fontweight="semibold")
    for idx, value in enumerate(ordered["latency_ms_per_sample"]):
        ax.text(value + max(ordered["latency_ms_per_sample"]) * 0.02, idx, f"{value:.3f}", va="center", fontsize=10)
    ax.set_xlim(0, max(ordered["latency_ms_per_sample"]) * 1.25)
    fig.tight_layout()
    fig.savefig(output_dir / "inference_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    ordered = frame.sort_values("params_m", ascending=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.barh(np.arange(len(ordered)), ordered["params_m"], color="#d6e8f7", edgecolor="#2c4a65")
    ax.set_yticks(np.arange(len(ordered)))
    ax.set_yticklabels(ordered["module"], fontsize=11)
    ax.set_xlabel("参数量/百万", fontsize=12)
    ax.set_title("各模块参数规模对比", fontsize=14, fontweight="semibold")
    for idx, value in enumerate(ordered["params_m"]):
        ax.text(value + max(ordered["params_m"]) * 0.02, idx, f"{value:.3f}", va="center", fontsize=10)
    ax.set_xlim(0, max(ordered["params_m"]) * 1.25)
    fig.tight_layout()
    fig.savefig(output_dir / "model_params.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()

