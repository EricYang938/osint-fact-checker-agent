"""
report.py — 評估報告生成
==========================

輸出：
  1. 終端機文字報告（classification + efficiency）
  2. PNG 圖表：混淆矩陣、Reward 分布、動作分布、Baseline 比較
  3. JSON 結果檔（供後續分析）

依賴 matplotlib，未安裝時只輸出文字報告。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from evaluate.metrics import (
    ClassificationReport, EfficiencyReport,
    EpisodeResult, LABELS,
    classification_report, efficiency_report,
)


# ── 文字報告 ──────────────────────────────────────────────

def print_full_report(
    results: list[EpisodeResult],
    title: str = "RL Model",
    baseline_results: Optional[dict[str, list[EpisodeResult]]] = None,
) -> tuple[ClassificationReport, EfficiencyReport]:
    """印出完整文字報告，回傳 (ClassificationReport, EfficiencyReport)。"""

    clf = classification_report(results)
    eff = efficiency_report(results)

    print(f"\n{'═'*52}")
    print(f"  評估報告：{title}")
    print(f"{'═'*52}")
    print(clf)
    print(eff)

    if baseline_results:
        print("\n  Baseline 比較（Macro F1）：")
        print(f"  {'Policy':<22} {'Acc':>7} {'F1':>7} {'Reward':>9} {'Steps':>7}")
        print(f"  {'─'*54}")
        # 先印 RL model
        print(
            f"  {title:<22} "
            f"{clf.accuracy:>7.3f} "
            f"{clf.macro_f1:>7.3f} "
            f"{eff.avg_reward:>+9.3f} "
            f"{eff.avg_steps:>7.2f}"
        )
        for bname, bresults in baseline_results.items():
            bc  = classification_report(bresults)
            be  = efficiency_report(bresults)
            print(
                f"  {bname:<22} "
                f"{bc.accuracy:>7.3f} "
                f"{bc.macro_f1:>7.3f} "
                f"{be.avg_reward:>+9.3f} "
                f"{be.avg_steps:>7.2f}"
            )
        print(f"  {'─'*54}")

    return clf, eff


# ── JSON 儲存 ─────────────────────────────────────────────

def save_results_json(
    results: list[EpisodeResult],
    output_path: str | Path,
) -> None:
    """把所有 EpisodeResult 存成 JSON，供後續分析。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(r) for r in results]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✓ 結果已存至 {output_path}")


# ── 圖表 ──────────────────────────────────────────────────

def save_plots(
    results: list[EpisodeResult],
    output_dir: str | Path,
    title: str = "RL Model",
    baseline_results: Optional[dict[str, list[EpisodeResult]]] = None,
) -> None:
    """
    輸出四張圖：
      1. confusion_matrix.png
      2. reward_distribution.png
      3. action_distribution.png
      4. baseline_comparison.png（若有 baseline_results）
    """
    try:
        import matplotlib
        matplotlib.use("Agg")   # 無頭模式（伺服器環境）
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("⚠ matplotlib 未安裝，跳過圖表輸出（pip install matplotlib）")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    clf = classification_report(results)
    eff = efficiency_report(results)

    # ── 1. 混淆矩陣 ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = np.array(clf.confusion, dtype=float)
    # 正規化為比例
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm / row_sums, 0)

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Proportion")

    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    short = ["false", "partial", "true"]
    ax.set_xticklabels(short, fontsize=10)
    ax.set_yticklabels(short, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {title}\nAccuracy={clf.accuracy:.3f}", fontsize=12)

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            val = int(cm[i][j])
            color = "white" if cm_norm[i][j] > 0.6 else "black"
            ax.text(j, i, f"{val}\n({cm_norm[i][j]:.0%})",
                    ha="center", va="center", fontsize=9, color=color)

    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✓ {path}")

    # ── 2. Reward 分布 ────────────────────────────────────
    rewards = [r.total_reward for r in results]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rewards, bins=20, color="#4A90D9", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(rewards), color="red", linestyle="--",
               label=f"mean={np.mean(rewards):+.2f}")
    ax.set_xlabel("Total Episode Reward", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Reward Distribution — {title}", fontsize=12)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "reward_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✓ {path}")

    # ── 3. 動作分布 ──────────────────────────────────────
    ACTION_NAMES = {0: "文字查核", 1: "爬蟲", 2: "圖片反查", 3: "提早結束"}
    COLORS       = ["#4A90D9", "#7B68EE", "#34D399", "#F59E0B"]

    dist  = eff.tool_distribution
    acts  = sorted(dist.keys())
    cnts  = [dist[a] for a in acts]
    names = [ACTION_NAMES.get(a, str(a)) for a in acts]
    total = sum(cnts) or 1

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, cnts, color=[COLORS[a % len(COLORS)] for a in acts], edgecolor="white")
    for bar, cnt in zip(bars, cnts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{cnt}\n({cnt/total:.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Action Distribution — {title}", fontsize=12)
    fig.tight_layout()
    path = output_dir / "action_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✓ {path}")

    # ── 4. Baseline 比較 ──────────────────────────────────
    if baseline_results:
        all_names  = [title] + list(baseline_results.keys())
        all_f1     = [clf.macro_f1]
        all_acc    = [clf.accuracy]
        all_reward = [eff.avg_reward]
        all_steps  = [eff.avg_steps]

        for bname, bresults in baseline_results.items():
            bc = classification_report(bresults)
            be = efficiency_report(bresults)
            all_f1.append(bc.macro_f1)
            all_acc.append(bc.accuracy)
            all_reward.append(be.avg_reward)
            all_steps.append(be.avg_steps)

        x = np.arange(len(all_names))
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))

        for ax_, data, ylabel, title_ in [
            (axes[0], all_f1,    "Macro F1",     "Macro F1 比較"),
            (axes[1], all_reward,"Avg Reward",    "平均 Reward 比較"),
            (axes[2], all_steps, "Avg Steps",     "平均步數比較"),
        ]:
            bars_ = ax_.bar(x, data,
                            color=["#E05A3A"] + ["#4A90D9"] * len(baseline_results),
                            edgecolor="white")
            ax_.set_xticks(x)
            ax_.set_xticklabels(all_names, rotation=15, ha="right", fontsize=9)
            ax_.set_ylabel(ylabel, fontsize=11)
            ax_.set_title(title_, fontsize=11)
            for bar_, val in zip(bars_, data):
                ax_.text(bar_.get_x() + bar_.get_width() / 2,
                         bar_.get_height() + abs(max(data) - min(data)) * 0.01,
                         f"{val:.2f}", ha="center", va="bottom", fontsize=8)

        patches = [
            mpatches.Patch(color="#E05A3A", label="RL Model"),
            mpatches.Patch(color="#4A90D9", label="Baseline"),
        ]
        fig.legend(handles=patches, loc="upper right", fontsize=9)
        fig.suptitle("RL Model vs Baselines", fontsize=13, fontweight="bold")
        fig.tight_layout()
        path = output_dir / "baseline_comparison.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"✓ {path}")
