"""
evaluate.py — 評估 CLI 入口
=============================

使用方式
--------
  # 用訓練好的 PPO 模型評估 20 筆樣本資料
  python evaluate.py --model models/ppo_best/best_model.zip --algo ppo

  # 同時跑所有 Baseline 做比較
  python evaluate.py --model models/ppo_best/best_model.zip --algo ppo --baselines

  # 使用自訂資料集（JSON 或 CSV）
  python evaluate.py --model models/ppo_best/best_model.zip --data data/my_claims.json

  # 只跑 Baseline（不需要模型）
  python evaluate.py --baselines-only

  # 輸出圖表到指定目錄
  python evaluate.py --model models/ppo_best/best_model.zip --output-dir results/run1
"""

import argparse
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="情報查核 Agent — 評估腳本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",     type=str, default=None,
                   help="訓練好的模型路徑（.zip）")
    p.add_argument("--algo",      choices=["ppo", "dqn"], default="ppo",
                   help="模型演算法（需與訓練時一致）")
    p.add_argument("--data",      type=str, default=None,
                   help="資料集路徑（JSON 或 CSV）；不指定則用內建樣本")
    p.add_argument("--output-dir",type=str, default="results",
                   help="報告與圖表輸出目錄")
    p.add_argument("--baselines", action="store_true",
                   help="同時跑所有 Baseline 並做比較")
    p.add_argument("--baselines-only", action="store_true",
                   help="只跑 Baseline，不需要 --model")
    p.add_argument("--max-steps", type=int, default=20,
                   help="每個 episode 最多幾步")
    p.add_argument("--no-plots",  action="store_true",
                   help="不輸出圖表（加速執行）")
    p.add_argument("--filter-difficulty", choices=["easy", "medium", "hard"], default=None,
                   help="只評估指定難度的樣本")
    return p.parse_args()


def main():
    args = parse_args()

    # ── Import ────────────────────────────────────────────
    try:
        from envs.fact_check_env import FactCheckEnv
    except ImportError:
        print("❌ 找不到 envs/fact_check_env.py，請在專案根目錄執行")
        sys.exit(1)

    from evaluate.dataset   import load_json, load_csv, load_sample
    from evaluate.baselines import ALL_BASELINES
    from evaluate.runner    import run_evaluation, SB3ModelPredictor
    from evaluate.report    import print_full_report, save_results_json, save_plots

    # ── 嘗試載入 FeatureEnvWrapper ──────────────────────
    try:
        from feature_engineering import FeatureEnvWrapper
        def env_factory():
            return FeatureEnvWrapper(FactCheckEnv())
        print("✓ 使用 FeatureEnvWrapper（32 維 obs）")
    except ImportError:
        def env_factory():
            return FactCheckEnv()
        print("⚠ FeatureEnvWrapper 不可用，使用原始 5 維 obs")

    # ── 載入資料集 ────────────────────────────────────────
    if args.data:
        dpath = Path(args.data)
        dataset = load_csv(dpath) if dpath.suffix == ".csv" else load_json(dpath)
    else:
        dataset = load_sample()
        print("ℹ 使用內建樣本資料集（20 筆）")

    if args.filter_difficulty:
        dataset = dataset.filter_by_difficulty(args.filter_difficulty)
        print(f"ℹ 篩選難度={args.filter_difficulty}，剩餘 {len(dataset)} 筆")

    print("\n資料集摘要：")
    print(dataset.summary())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 執行 Baseline ────────────────────────────────────
    baseline_results = {}
    if args.baselines or args.baselines_only:
        print("\n" + "─" * 52)
        print("  執行 Baselines…")
        for bl in ALL_BASELINES:
            print(f"\n▶ {bl.name}")
            bl_results = run_evaluation(
                env_factory=env_factory,
                predictor=bl,
                dataset=dataset,
                max_steps=args.max_steps,
                verbose=True,
            )
            baseline_results[bl.name] = bl_results
            save_results_json(bl_results, output_dir / f"results_{bl.name}.json")

    if args.baselines_only:
        # 只跑 Baseline 時，用 SequentialBaseline 當主角印完整報告
        from evaluate.report import print_full_report
        from evaluate.baselines import SequentialBaseline
        main_results = baseline_results.get("sequential", list(baseline_results.values())[0])
        print_full_report(main_results, "sequential (main)", {
            k: v for k, v in baseline_results.items() if k != "sequential"
        })
        return

    # ── 執行 RL 模型 ──────────────────────────────────────
    if args.model is None:
        print("❌ 請指定 --model 或使用 --baselines-only")
        sys.exit(1)

    try:
        from stable_baselines3 import PPO, DQN
        AlgoCls = {"ppo": PPO, "dqn": DQN}[args.algo]
        model = AlgoCls.load(args.model, env=env_factory())
        predictor = SB3ModelPredictor(model, deterministic=True)
        model_name = f"{args.algo.upper()} ({Path(args.model).stem})"
    except ImportError:
        print("❌ 請安裝 stable-baselines3：pip install stable-baselines3[extra]")
        sys.exit(1)
    except FileNotFoundError:
        print(f"❌ 找不到模型檔案：{args.model}")
        sys.exit(1)

    print(f"\n▶ 評估模型：{model_name}")
    rl_results = run_evaluation(
        env_factory=env_factory,
        predictor=predictor,
        dataset=dataset,
        max_steps=args.max_steps,
        verbose=True,
    )

    # ── 輸出報告 ──────────────────────────────────────────
    clf, eff = print_full_report(rl_results, model_name, baseline_results or None)

    save_results_json(rl_results, output_dir / "results_rl_model.json")

    if not args.no_plots:
        print("\n📊 輸出圖表…")
        save_plots(
            rl_results,
            output_dir=output_dir,
            title=model_name,
            baseline_results=baseline_results or None,
        )

    print(f"\n✅ 所有輸出已存至 {output_dir}/")
    print(f"   Macro F1  : {clf.macro_f1:.4f}")
    print(f"   Accuracy  : {clf.accuracy:.4f}")
    print(f"   Avg Reward: {eff.avg_reward:+.4f}")


if __name__ == "__main__":
    main()
