"""
metrics.py — 評估指標計算
===========================

兩組指標：

A. 分類準確度（對照標注標籤）
   accuracy, precision, recall, f1（macro / per-class）
   混淆矩陣

B. 策略效率（RL 行為分析）
   avg_steps, early_stop_rate, tool_distribution
   avg_reward, cost_per_correct（每正確預測花幾步）
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

LABELS     = ["false", "partially_true", "true"]
LABEL2INT  = {l: i for i, l in enumerate(LABELS)}


# ════════════════════════════════════════════════════════
#  單筆結果
# ════════════════════════════════════════════════════════

@dataclass
class EpisodeResult:
    """一個 claim 的完整執行結果。"""
    claim_id:       str
    claim:          str
    true_label:     str          # ground truth
    pred_label:     str          # 模型預測
    pred_score:     float        # 可信度分數 0~1

    # policy stats
    actions:        list[int]    = field(default_factory=list)
    rewards:        list[float]  = field(default_factory=list)
    total_reward:   float        = 0.0
    n_steps:        int          = 0
    early_stopped:  bool         = False
    truncated:      bool         = False

    @property
    def is_correct(self) -> bool:
        return self.pred_label == self.true_label

    @property
    def tool_calls(self) -> int:
        """工具調用次數（排除 action=3）。"""
        return sum(1 for a in self.actions if a != 3)


# ════════════════════════════════════════════════════════
#  A. 分類指標
# ════════════════════════════════════════════════════════

@dataclass
class ClassificationReport:
    accuracy:   float
    macro_p:    float
    macro_r:    float
    macro_f1:   float

    per_class:  dict   = field(default_factory=dict)
    confusion:  list   = field(default_factory=list)   # 3×3 matrix
    n_samples:  int    = 0

    def __str__(self) -> str:
        lines = [
            f"\n{'─'*52}",
            f"  Classification Report   (n={self.n_samples})",
            f"{'─'*52}",
            f"  {'Label':<16} {'P':>6} {'R':>6} {'F1':>6} {'N':>5}",
            f"  {'─'*46}",
        ]
        for label in LABELS:
            pc = self.per_class.get(label, {})
            lines.append(
                f"  {label:<16} "
                f"{pc.get('precision', 0):>6.3f} "
                f"{pc.get('recall', 0):>6.3f} "
                f"{pc.get('f1', 0):>6.3f} "
                f"{pc.get('support', 0):>5}"
            )
        lines += [
            f"  {'─'*46}",
            f"  {'macro avg':<16} {self.macro_p:>6.3f} {self.macro_r:>6.3f} {self.macro_f1:>6.3f}",
            f"  Accuracy : {self.accuracy:.4f}",
            f"{'─'*52}",
            "",
            "  Confusion Matrix (row=true, col=pred):",
            f"  {'':>6} " + " ".join(f"{l[:5]:>8}" for l in LABELS),
        ]
        for i, row in enumerate(self.confusion):
            lines.append(f"  {LABELS[i][:5]:>6} " + " ".join(f"{v:>8}" for v in row))
        lines.append(f"{'─'*52}")
        return "\n".join(lines)


def classification_report(results: list[EpisodeResult]) -> ClassificationReport:
    n = len(results)
    if n == 0:
        return ClassificationReport(0, 0, 0, 0)

    y_true = [LABEL2INT[r.true_label] for r in results]
    y_pred = [LABEL2INT.get(r.pred_label, 0) for r in results]

    n_cls = len(LABELS)
    cm = [[0] * n_cls for _ in range(n_cls)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / n

    per_class = {}
    ps, rs, fs = [], [], []
    for i, label in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n_cls)) - tp
        fn = sum(cm[i][j] for j in range(n_cls)) - tp
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class[label] = {
            "precision": round(p, 4),
            "recall":    round(r, 4),
            "f1":        round(f1, 4),
            "support":   sum(cm[i]),
        }
        ps.append(p); rs.append(r); fs.append(f1)

    return ClassificationReport(
        accuracy  = round(accuracy, 4),
        macro_p   = round(float(np.mean(ps)), 4),
        macro_r   = round(float(np.mean(rs)), 4),
        macro_f1  = round(float(np.mean(fs)), 4),
        per_class = per_class,
        confusion = cm,
        n_samples = n,
    )


# ════════════════════════════════════════════════════════
#  B. 策略效率指標
# ════════════════════════════════════════════════════════

@dataclass
class EfficiencyReport:
    n_episodes:       int
    avg_reward:       float
    std_reward:       float
    avg_steps:        float
    early_stop_rate:  float   # proportion of episodes ending with action 3
    truncation_rate:  float
    avg_tool_calls:   float
    tool_distribution: dict   = field(default_factory=dict)  # action → count
    cost_per_correct: Optional[float] = None   # avg steps / correct predictions

    def __str__(self) -> str:
        ACTION_NAMES = {0: "文字查核", 1: "爬蟲", 2: "圖片反查", 3: "提早結束"}
        total_actions = sum(self.tool_distribution.values()) or 1
        lines = [
            f"\n{'─'*52}",
            f"  Policy Efficiency Report  (n={self.n_episodes})",
            f"{'─'*52}",
            f"  avg_reward       : {self.avg_reward:+.3f} ± {self.std_reward:.3f}",
            f"  avg_steps        : {self.avg_steps:.2f}",
            f"  avg_tool_calls   : {self.avg_tool_calls:.2f}",
            f"  early_stop_rate  : {self.early_stop_rate*100:.1f}%",
            f"  truncation_rate  : {self.truncation_rate*100:.1f}%",
        ]
        if self.cost_per_correct is not None:
            lines.append(f"  cost_per_correct : {self.cost_per_correct:.2f} steps")
        lines += ["", "  Action Distribution:"]
        for act, cnt in sorted(self.tool_distribution.items()):
            pct = cnt / total_actions * 100
            bar = "█" * int(pct / 5)
            lines.append(f"    {ACTION_NAMES.get(act, str(act)):<10} {bar:<20} {pct:.0f}%")
        lines.append(f"{'─'*52}")
        return "\n".join(lines)


def efficiency_report(results: list[EpisodeResult]) -> EfficiencyReport:
    n = len(results)
    if n == 0:
        return EfficiencyReport(0, 0, 0, 0, 0, 0, 0)

    rewards    = [r.total_reward for r in results]
    steps      = [r.n_steps for r in results]
    tool_calls = [r.tool_calls for r in results]
    early      = [r.early_stopped for r in results]
    trunc      = [r.truncated for r in results]

    tool_dist: dict[int, int] = defaultdict(int)
    for r in results:
        for a in r.actions:
            tool_dist[a] += 1

    correct = [r for r in results if r.is_correct]
    cpc = (
        np.mean([r.n_steps for r in correct])
        if correct else None
    )

    return EfficiencyReport(
        n_episodes       = n,
        avg_reward       = round(float(np.mean(rewards)), 4),
        std_reward       = round(float(np.std(rewards)),  4),
        avg_steps        = round(float(np.mean(steps)),   3),
        early_stop_rate  = round(float(np.mean(early)),   4),
        truncation_rate  = round(float(np.mean(trunc)),   4),
        avg_tool_calls   = round(float(np.mean(tool_calls)), 3),
        tool_distribution= dict(tool_dist),
        cost_per_correct = round(float(cpc), 3) if cpc else None,
    )
