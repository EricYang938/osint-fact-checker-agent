"""
train.py — 情報查核 Agent 強化學習訓練腳本
=============================================

對應 envs/fact_check_env.py 的規格：
  State  : Box(5,) float32
             [0] step_ratio          當前步數 / max_steps
             [1] text_api_used       文字查核 API 是否已呼叫 (0/1)
             [2] crawler_used        爬蟲是否已呼叫 (0/1)
             [3] image_api_used      圖片反查 API 是否已呼叫 (0/1)
             [4] cost_ratio          當前成本 / 預算上限
  Action : Discrete(4)
             0 → 調用文字查核 API
             1 → 調用爬蟲
             2 → 調用圖片反查 API
             3 → 提早結束，準備生成報告
  Reward :
             +5   成功提早結束
             -2   重複調用同一工具
             -3   邏輯錯誤（非圖片新聞卻按 Action 2）
             -5   盲目爬蟲（無 discovered_urls 卻按 Action 1）
             -10  超出步數上限（truncated）

使用方式
--------
  # 基本訓練（PPO，預設）
  python train.py

  # 換 DQN、自訂 timesteps
  python train.py --algo dqn --timesteps 200000

  # 繼續上次訓練
  python train.py --resume models/ppo_best/best_model.zip

  # 評估已訓練的模型
  python train.py --eval-only models/ppo_best/best_model.zip --eval-episodes 20
"""

import argparse
import os
import time
from pathlib import Path
from feature_engineering import FeatureEnvWrapper

import numpy as np

# ── 可用性檢查 ───────────────────────────────────────────
try:
    import gymnasium as gym
    from stable_baselines3 import PPO, DQN
    from stable_baselines3.common.callbacks import (
        BaseCallback,
        CheckpointCallback,
        EvalCallback,
    )
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.results_plotter import load_results, ts2xy
    from stable_baselines3.common.vec_env import DummyVecEnv
except ImportError as e:
    raise SystemExit(
        f"缺少套件：{e}\n請執行：pip install stable-baselines3[extra] gymnasium"
    )

try:
    from envs.fact_check_env import FactCheckEnv
except ImportError:
    raise SystemExit(
        "找不到 envs/fact_check_env.py，請確認你在專案根目錄執行此腳本"
    )


# ════════════════════════════════════════════════════════
#  設定
# ════════════════════════════════════════════════════════

ALGO_MAP = {"ppo": PPO, "dqn": DQN}

HYPERPARAMS = {
    "ppo": dict(
        policy="MlpPolicy",
        learning_rate=3e-4,
        n_steps=2048,           # 每次 rollout 收集的 timesteps
        batch_size=64,
        n_epochs=10,            # 每次 rollout 訓練幾輪
        gamma=0.99,             # 折扣因子
        gae_lambda=0.95,        # GAE λ
        clip_range=0.2,
        ent_coef=0.01,          # 熵獎勵，鼓勵探索
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log="logs/",
    ),
    "dqn": dict(
        policy="MlpPolicy",
        learning_rate=1e-4,
        buffer_size=50_000,     # Replay buffer 大小
        learning_starts=1_000,  # 開始訓練前先收集幾步
        batch_size=64,
        tau=0.005,              # 目標網路軟更新係數
        gamma=0.99,
        train_freq=4,           # 每幾步更新一次
        gradient_steps=1,
        target_update_interval=1_000,
        exploration_fraction=0.3,   # 前 30% timesteps ε 線性衰減
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1,
        tensorboard_log="logs/",
    ),
}


# ════════════════════════════════════════════════════════
#  Callbacks
# ════════════════════════════════════════════════════════

class TrainingProgressCallback(BaseCallback):
    """
    每隔固定步數印出訓練進度摘要：
    timestep / 平均 reward / 平均 episode 長度
    """

    def __init__(self, log_interval: int = 5_000, verbose: int = 1):
        super().__init__(verbose)
        self.log_interval = log_interval
        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int]   = []
        self._ep_reward_buf = 0.0
        self._ep_len_buf    = 0

    def _on_step(self) -> bool:
        self._ep_reward_buf += float(self.locals["rewards"][0])
        self._ep_len_buf    += 1

        done = self.locals["dones"][0]
        if done:
            self._episode_rewards.append(self._ep_reward_buf)
            self._episode_lengths.append(self._ep_len_buf)
            self._ep_reward_buf = 0.0
            self._ep_len_buf    = 0

        if self.num_timesteps % self.log_interval == 0 and self._episode_rewards:
            last_n = min(50, len(self._episode_rewards))
            mean_r = np.mean(self._episode_rewards[-last_n:])
            mean_l = np.mean(self._episode_lengths[-last_n:])
            print(
                f"[step {self.num_timesteps:>8,}]  "
                f"mean_reward={mean_r:+.3f}  "
                f"mean_ep_len={mean_l:.1f}  "
                f"episodes={len(self._episode_rewards)}"
            )
        return True  # True = 繼續訓練


class EarlyStopOnRewardCallback(BaseCallback):
    """
    當最近 N 個 episode 的平均 reward 超過門檻時提早停止，
    避免過度訓練或在 reward 已飽和時繼續燒時間。
    """

    def __init__(
        self,
        reward_threshold: float = 4.5,
        n_eval_episodes: int   = 50,
        check_interval: int    = 10_000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.reward_threshold = reward_threshold
        self.n_eval_episodes  = n_eval_episodes
        self.check_interval   = check_interval
        self._rewards: list[float] = []

    def _on_step(self) -> bool:
        if self.locals["dones"][0]:
            ep_info = self.locals.get("infos", [{}])[0].get("episode")
            if ep_info:
                self._rewards.append(ep_info["r"])

        if (
            self.num_timesteps % self.check_interval == 0
            and len(self._rewards) >= self.n_eval_episodes
        ):
            mean_r = np.mean(self._rewards[-self.n_eval_episodes:])
            if self.verbose:
                print(f"[EarlyStopping] mean_reward = {mean_r:.3f}  (門檻 {self.reward_threshold})")
            if mean_r >= self.reward_threshold:
                print(f"✓ 達到停止門檻 {self.reward_threshold}，提早結束訓練")
                return False  # False = 停止訓練
        return True


# ════════════════════════════════════════════════════════
#  工廠函式
# ════════════════════════════════════════════════════════

def make_env(log_dir: str | None = None, seed: int = 0):
    """建立單一環境，套上 Monitor（必要，讓 EvalCallback 能讀 episode stats）。"""
    
    env = FeatureEnvWrapper(FactCheckEnv())
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        env = Monitor(env, log_dir)
    return env


def build_model(algo: str, env, resume_path: str | None, run_name: str):
    """建立或載入模型。"""
    AlgoCls = ALGO_MAP[algo]
    params   = HYPERPARAMS[algo].copy()

    if resume_path:
        print(f"⏩ 從 checkpoint 繼續訓練：{resume_path}")
        model = AlgoCls.load(resume_path, env=env, **{
            k: v for k, v in params.items()
            if k not in ("policy", "verbose", "tensorboard_log")
        })
        model.tensorboard_log = params.get("tensorboard_log")
    else:
        model = AlgoCls(env=env, **params)

    return model


# ════════════════════════════════════════════════════════
#  訓練
# ════════════════════════════════════════════════════════

def train(args):
    algo       = args.algo.lower()
    timesteps  = args.timesteps
    resume     = args.resume
    run_name   = f"{algo}_{int(time.time())}"

    # ── 目錄 ─────────────────────────────────────────────
    log_dir    = f"logs/{run_name}"
    model_dir  = f"models/{run_name}"
    best_dir   = f"models/{algo}_best"
    os.makedirs(log_dir,   exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(best_dir,  exist_ok=True)

    print(f"\n{'='*55}")
    print(f"  演算法  : {algo.upper()}")
    print(f"  Timesteps : {timesteps:,}")
    print(f"  Run name  : {run_name}")
    print(f"{'='*55}\n")

    # ── 建立環境 ──────────────────────────────────────────
    train_env = DummyVecEnv([lambda: make_env(log_dir)])
    eval_env  = DummyVecEnv([lambda: make_env()])         # 評估用，不寫 log

    # ── 環境健康檢查（只在非 resume 時跑）────────────────
    if not resume:
        print("🔍 執行環境健康檢查（check_env）…")
        try:
            check_env(FactCheckEnv(), warn=True)
            print("✓ 環境檢查通過\n")
        except Exception as e:
            print(f"⚠ 環境檢查警告：{e}\n（仍繼續訓練）\n")

    # ── 建立模型 ──────────────────────────────────────────
    model = build_model(algo, train_env, resume, run_name)

    # ── Callbacks ─────────────────────────────────────────
    callbacks = [
        # 每 10,000 步存一個 checkpoint
        CheckpointCallback(
            save_freq=10_000,
            save_path=model_dir,
            name_prefix=f"{algo}_ckpt",
            verbose=1,
        ),
        # 每 5,000 步在 eval_env 跑 5 episode，存最優模型
        EvalCallback(
            eval_env,
            best_model_save_path=best_dir,
            log_path=log_dir,
            eval_freq=5_000,
            n_eval_episodes=5,
            deterministic=True,
            render=False,
            verbose=1,
        ),
        # 自訂進度列印
        TrainingProgressCallback(log_interval=5_000),
        # 達到門檻自動停止
        EarlyStopOnRewardCallback(
            reward_threshold=4.5,
            n_eval_episodes=50,
            check_interval=10_000,
        ),
    ]

    # ── 開始訓練 ──────────────────────────────────────────
    print(f"🚀 開始訓練，共 {timesteps:,} timesteps…")
    print(f"   TensorBoard：tensorboard --logdir logs/\n")

    t0 = time.time()
    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        tb_log_name=run_name,
        reset_num_timesteps=(resume is None),
    )
    elapsed = time.time() - t0

    # ── 儲存最終模型 ──────────────────────────────────────
    final_path = f"{model_dir}/final_model"
    model.save(final_path)
    print(f"\n✅ 訓練完成（{elapsed:.0f}s）")
    print(f"   最終模型：{final_path}.zip")
    print(f"   最優模型：{best_dir}/best_model.zip")

    train_env.close()
    eval_env.close()

    # ── 自動跑評估 ────────────────────────────────────────
    if args.auto_eval:
        print("\n📊 訓練結束，自動執行評估…\n")
        evaluate(f"{best_dir}/best_model.zip", algo, n_episodes=args.eval_episodes)


# ════════════════════════════════════════════════════════
#  評估
# ════════════════════════════════════════════════════════

def evaluate(model_path: str, algo: str, n_episodes: int = 10):
    AlgoCls = ALGO_MAP[algo]

    if not Path(model_path).exists() and not Path(model_path + ".zip").exists():
        raise FileNotFoundError(f"找不到模型檔案：{model_path}")

    env   = FactCheckEnv()
    model = AlgoCls.load(model_path, env=env)

    ACTION_NAMES = ["文字查核 API", "爬蟲", "圖片反查 API", "提早結束"]
    ACTION_COUNTS = [0, 0, 0, 0]

    rewards, lengths = [], []
    early_stops = 0

    print(f"{'─'*50}")
    print(f"  模型    : {model_path}")
    print(f"  演算法  : {algo.upper()}")
    print(f"  Episodes: {n_episodes}")
    print(f"{'─'*50}")

    for ep in range(n_episodes):
        obs, info = env.reset()
        ep_reward = 0.0
        ep_len    = 0
        ep_actions = []

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += reward
            ep_len    += 1
            ep_actions.append(int(action))
            ACTION_COUNTS[int(action)] += 1

            if terminated or truncated:
                if int(action) == 3 and terminated:
                    early_stops += 1
                break

        rewards.append(ep_reward)
        lengths.append(ep_len)

        action_str = " → ".join(ACTION_NAMES[a] for a in ep_actions)
        print(
            f"  Ep {ep+1:>2} | reward={ep_reward:+.1f} | "
            f"steps={ep_len} | {action_str}"
        )

    env.close()

    print(f"\n{'─'*50}")
    print(f"  平均 reward    : {np.mean(rewards):+.3f} ± {np.std(rewards):.3f}")
    print(f"  平均 episode長 : {np.mean(lengths):.1f}")
    print(f"  提早結束率     : {early_stops}/{n_episodes} ({early_stops/n_episodes*100:.0f}%)")
    print(f"\n  動作分佈：")
    total_actions = sum(ACTION_COUNTS)
    for i, (name, cnt) in enumerate(zip(ACTION_NAMES, ACTION_COUNTS)):
        bar = "█" * int(cnt / max(total_actions, 1) * 20)
        print(f"    {i} {name:<14} {bar:<20} {cnt:>4} ({cnt/max(total_actions,1)*100:.0f}%)")
    print(f"{'─'*50}")


# ════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="情報查核 Agent — RL 訓練腳本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--algo", choices=["ppo", "dqn"], default="ppo",
        help="RL 演算法",
    )
    p.add_argument(
        "--timesteps", type=int, default=100_000,
        help="總訓練 timesteps",
    )
    p.add_argument(
        "--resume", type=str, default=None, metavar="PATH",
        help="從 checkpoint .zip 繼續訓練",
    )
    p.add_argument(
        "--eval-only", type=str, default=None, metavar="PATH",
        help="只做評估，不訓練（傳入模型路徑）",
    )
    p.add_argument(
        "--eval-episodes", type=int, default=10,
        help="評估時跑幾個 episode",
    )
    p.add_argument(
        "--auto-eval", action="store_true",
        help="訓練結束後自動評估最優模型",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.eval_only:
        # ── 純評估模式 ────────────────────────────────────
        evaluate(args.eval_only, args.algo, n_episodes=args.eval_episodes)
    else:
        # ── 訓練模式 ──────────────────────────────────────
        train(args)
