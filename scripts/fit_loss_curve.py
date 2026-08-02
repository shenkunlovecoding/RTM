#!/usr/bin/env python3
"""
从 train.log 中提取 train loss 和 eval loss，拟合并导出曲线图。

用法:
    python scripts/fit_loss_curve.py [log_path] [--smooth S] [--out OUT]

默认读取 out/ 下最近修改的 train.log。
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import uniform_filter1d


def find_default_log() -> Path:
    """在 out/ 子目录下找最近修改的 train.log"""
    candidates = sorted(Path("out").rglob("train.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        sys.exit("未找到任何 out/**/train.log")
    return candidates[0]


def parse_log(path: Path):
    """解析 train.log，返回 (train_steps, train_losses, eval_steps, eval_losses)"""
    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    # 正则提取 metrics= 和 eval= 后的 JSON
    metric_re = re.compile(r"\bmetrics=(\{.*?\})\s*$")
    eval_re = re.compile(r"\beval=(\{.*?\})\s*$")

    with open(path, encoding="utf-8") as f:
        for line in f:
            m = metric_re.search(line)
            if m:
                try:
                    obj = json.loads(m.group(1))
                    if "step" in obj and "loss" in obj:
                        train_steps.append(obj["step"])
                        train_losses.append(obj["loss"])
                except json.JSONDecodeError:
                    continue

            m = eval_re.search(line)
            if m:
                try:
                    obj = json.loads(m.group(1))
                    if "step" in obj and "eval_loss" in obj:
                        eval_steps.append(obj["step"])
                        eval_losses.append(obj["eval_loss"])
                except json.JSONDecodeError:
                    continue

    return (
        np.array(train_steps, dtype=np.float64),
        np.array(train_losses, dtype=np.float64),
        np.array(eval_steps, dtype=np.float64),
        np.array(eval_losses, dtype=np.float64),
    )


def fit_smooth(x, y, smooth: int = 15, n_interp: int = 500):
    """对 (x, y) 做滑动平均 + 样条插值，返回 (x_dense, y_dense) 用于平滑绘图"""
    if len(x) < 4:
        return x, y

    # 滑动平均去噪
    y_sm = uniform_filter1d(y, size=min(smooth, len(y)))

    # 样条插值
    k = min(3, len(x) - 1)
    spline = make_interp_spline(x, y_sm, k=k)
    x_dense = np.linspace(x[0], x[-1], n_interp)
    y_dense = spline(x_dense)

    return x_dense, y_dense


def plot_and_export(
    train_steps, train_losses,
    eval_steps, eval_losses,
    out_path: Path,
    smooth: int = 15,
):
    """绘图并导出"""
    fig, ax = plt.subplots(figsize=(14, 7))

    # --- 原始 train loss（半透明散点） ---
    ax.scatter(
        train_steps, train_losses,
        s=2, alpha=0.18, color="#1f77b4",
        label="Train Loss (raw, per 25 steps)",
    )

    # --- 拟合 train loss 曲线 ---
    tx_dense, ty_dense = fit_smooth(train_steps, train_losses, smooth=smooth)
    ax.plot(tx_dense, ty_dense, color="#1f77b4", linewidth=1.8, label="Train Loss (smoothed)")

    # --- Eval loss 散点 + 连线 ---
    if len(eval_steps) > 0:
        ax.scatter(
            eval_steps, eval_losses,
            s=40, marker="D", color="#d62728", zorder=5,
            label="Eval Loss",
        )
        if len(eval_steps) >= 3:
            ex_dense, ey_dense = fit_smooth(eval_steps, eval_losses, smooth=max(3, len(eval_steps)//3), n_interp=300)
            ax.plot(ex_dense, ey_dense, color="#d62728", linewidth=1.8, linestyle="--", label="Eval Loss (smoothed)")

    ax.set_xlabel("Step", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("RTM-1 Training & Evaluation Loss Curve", fontsize=14)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    fig.tight_layout()

    # 导出 PNG
    png_path = out_path.with_suffix(".png")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"📈 曲线图已导出: {png_path}")

    # 同时导出 PDF
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"📄 曲线图已导出: {pdf_path}")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="从 train.log 拟合 loss 曲线并导出")
    parser.add_argument("log_path", nargs="?", help="train.log 路径（默认自动查找）")
    parser.add_argument("--smooth", type=int, default=15, help="滑动平均窗口大小 (默认 15)")
    parser.add_argument("--out", default=None, help="输出图片路径（不含后缀，默认与 log 同目录 loss_curve）")
    args = parser.parse_args()

    log_path = Path(args.log_path) if args.log_path else find_default_log()
    if not log_path.exists():
        sys.exit(f"文件不存在: {log_path}")

    out_path = Path(args.out) if args.out else log_path.parent / "loss_curve"

    print(f"📂 读取: {log_path} ({log_path.stat().st_size / 1024:.0f} KB)")
    train_steps, train_losses, eval_steps, eval_losses = parse_log(log_path)

    print(f"✅ Train 数据点: {len(train_steps)} (step {train_steps[0]:.0f} → {train_steps[-1]:.0f})")
    print(f"✅ Eval  数据点: {len(eval_steps)}")
    if len(eval_steps) > 0:
        print(f"   Eval loss: {eval_losses[0]:.4f} → {eval_losses[-1]:.4f}")
    print(f"   Final train loss (raw): {train_losses[-1]:.4f}")

    plot_and_export(train_steps, train_losses, eval_steps, eval_losses, out_path, smooth=args.smooth)


if __name__ == "__main__":
    main()
