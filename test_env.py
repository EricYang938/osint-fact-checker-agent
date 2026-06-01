import os
import sys
from dotenv import load_dotenv

# ── 1. 載入環境變數 (優先於所有邏輯) ──
# 這會自動去專案根目錄尋找 .env 檔案，並把裡面的金鑰掛載進 os.environ
load_dotenv()

# ── 2. 路徑防禦 ──
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import gymnasium as gym
from envs.fact_check_env import FactCheckEnv

def main():
    print("=== 開始測試多模態 Gymnasium 環境 ===")
    env = FactCheckEnv(max_steps=5)
    
    # 你在查核中心找到的假消息文字
    test_text_query = "吃一包鹽酥雞，代謝要6年"
    obs, info = env.reset(options={"query": test_text_query})
    
    print(f"初始 Observation: {obs}")
    print(f"初始 Query: {info['query']}\n")
    
    done = False
    step_count = 0
    
    # 建立文字測試劇本：先呼叫事實查核 API (0) -> 證據收集完畢，提早結束 (3)
    test_actions = [0, 3] 
    
    while not done:
        step_count += 1
        
        if step_count <= len(test_actions):
            action = test_actions[step_count - 1]
        else:
            action = env.action_space.sample()
            
        print(f"--- 步驟 {step_count} : Agent 決定執行 Action {action} ---")
        
        # ── 以下是你漏掉的核心執行與更新區塊 ──
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        
        print(f"獲得 Reward: {reward}")
        tool_output = info.get('latest_tool_output', {})
        print(f"最新工具回傳摘要: {str(tool_output)[:200]}...") # 稍微印長一點，方便看 JSON
        
        # 更新迴圈終止條件
        done = terminated or truncated
        if done:
            print(f"\n=== Episode 結束! Terminated: {terminated}, Truncated: {truncated} ===")

if __name__ == "__main__":
    main()