"""
dataset.py — 標注資料集載入器
==============================

支援本地 JSON / CSV，以及未來接入 FakeNewsNet / CLEF 的介面。

資料格式（JSON）：
  {
    "id":          "TW001",
    "claim":       "新聞聲稱的文字",
    "label":       "true" | "false" | "partially_true",
    "has_image":   true | false,
    "difficulty":  "easy" | "medium" | "hard",   （可選）
    "source_urls": ["https://..."],               （可選）
    "notes":       "標注說明"                      （可選）
  }
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

VALID_LABELS = {"true", "false", "partially_true"}
LABEL_TO_INT = {"true": 2, "partially_true": 1, "false": 0}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}


@dataclass
class Claim:
    id:          str
    claim:       str
    label:       str                          # "true" / "false" / "partially_true"
    has_image:   bool   = False
    difficulty:  str    = "medium"
    source_urls: list   = field(default_factory=list)
    notes:       str    = ""

    @property
    def label_int(self) -> int:
        return LABEL_TO_INT[self.label]

    def __post_init__(self):
        if self.label not in VALID_LABELS:
            raise ValueError(
                f"[{self.id}] 無效標籤 '{self.label}'，"
                f"必須是 {VALID_LABELS}"
            )


class ClaimDataset:
    """標注聲稱資料集，可迭代、可篩選。"""

    def __init__(self, claims: list[Claim]):
        self._claims = claims

    def __len__(self) -> int:
        return len(self._claims)

    def __iter__(self) -> Iterator[Claim]:
        return iter(self._claims)

    def __getitem__(self, idx: int) -> Claim:
        return self._claims[idx]

    # ── 篩選 ──────────────────────────────────────────────

    def filter_by_label(self, label: str) -> "ClaimDataset":
        return ClaimDataset([c for c in self._claims if c.label == label])

    def filter_by_difficulty(self, difficulty: str) -> "ClaimDataset":
        return ClaimDataset([c for c in self._claims if c.difficulty == difficulty])

    def filter_has_image(self) -> "ClaimDataset":
        return ClaimDataset([c for c in self._claims if c.has_image])

    # ── 統計 ──────────────────────────────────────────────

    def label_distribution(self) -> dict[str, int]:
        dist = {label: 0 for label in VALID_LABELS}
        for c in self._claims:
            dist[c.label] += 1
        return dist

    def summary(self) -> str:
        dist = self.label_distribution()
        diff = {}
        for c in self._claims:
            diff[c.difficulty] = diff.get(c.difficulty, 0) + 1
        lines = [
            f"  總計     : {len(self)} 筆",
            f"  true     : {dist['true']}",
            f"  false    : {dist['false']}",
            f"  partially: {dist['partially_true']}",
            f"  含圖片   : {sum(c.has_image for c in self._claims)}",
        ]
        for d, n in sorted(diff.items()):
            lines.append(f"  難度 {d:<6}: {n}")
        return "\n".join(lines)


# ── 載入器 ────────────────────────────────────────────────

def load_json(path: str | Path) -> ClaimDataset:
    """從 JSON 檔載入資料集（格式見模組說明）。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到資料集：{path}")

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError("JSON 格式應為 list of objects")

    claims = []
    for i, item in enumerate(raw):
        try:
            claims.append(Claim(
                id          = str(item.get("id", f"auto_{i}")),
                claim       = str(item["claim"]),
                label       = str(item["label"]).lower(),
                has_image   = bool(item.get("has_image", False)),
                difficulty  = str(item.get("difficulty", "medium")),
                source_urls = list(item.get("source_urls", [])),
                notes       = str(item.get("notes", "")),
            ))
        except (KeyError, ValueError) as e:
            print(f"⚠ 跳過第 {i} 筆（{e}）")

    print(f"✓ 載入 {len(claims)} 筆標注聲稱")
    return ClaimDataset(claims)


def load_csv(path: str | Path) -> ClaimDataset:
    """
    從 CSV 載入（欄位：id, claim, label, has_image, difficulty）。
    相容 FakeNewsNet 格式。
    """
    path = Path(path)
    claims = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                raw_label = str(row.get("label", "false")).lower()
                # FakeNewsNet 用 "real" / "fake"
                label_map = {"real": "true", "fake": "false",
                             "true": "true", "false": "false",
                             "partially_true": "partially_true"}
                label = label_map.get(raw_label, "false")
                claims.append(Claim(
                    id        = str(row.get("id", f"csv_{i}")),
                    claim     = str(row.get("claim", row.get("title", ""))),
                    label     = label,
                    has_image = str(row.get("has_image", "")).lower() == "true",
                    difficulty= str(row.get("difficulty", "medium")),
                ))
            except Exception as e:
                print(f"⚠ 跳過第 {i} 列（{e}）")

    print(f"✓ 從 CSV 載入 {len(claims)} 筆")
    return ClaimDataset(claims)


def load_sample() -> ClaimDataset:
    """載入內建的 20 筆台灣假新聞樣本。"""
    here = Path(__file__).parent.parent / "data" / "sample_claims.json"
    return load_json(here)
