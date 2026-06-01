##  1. 目前已完成 

- **客製化 Gymnasium 環境 (`envs/fact_check_env.py`)**：已完全符合 OpenAI/Farama 標準，可直接對接 Stable-Baselines3 或 Ray RLlib。
- **多模態工具鏈 (`tools/`)**：
  - `FactCheckAPI` (文字)：串接 Google Fact Check Tools。
  - `ImageSearchAPI` (影像)：串接 SerpApi Google Lens，防堵「舊圖新用」。
  - `NewsCrawler` (爬蟲)：非同步 Playwright 爬蟲。內建 TVBS/UDN 專屬解析器，以及**通用網頁解析器 (Generic Parser)** 備援，遇到未知網域也能無腦抓取 `<p>` 標籤，保證不 Crash。
- **金鑰防護與 Mock 模式**：沒有 API Key 時，系統會自動切換為 Mock (假資料) 模式，讓你前期 Debug 不用燒錢。

---

##  2. 環境 API 規格書 


### Observation Space (狀態空間)
`Box(low=0.0, high=1.0, shape=(5,), dtype=np.float32)`
這是一個 5 維的浮點數陣列，記錄了 Agent 當前的進度與工具使用狀態：
* `obs[0]`: 當前步數比例 (current_step / max_steps)
* `obs[1]`: 文字查核 API 是否已呼叫過 (0.0 或 1.0)
* `obs[2]`: 網頁爬蟲是否已呼叫過 (0.0 或 1.0)
* `obs[3]`: 圖片查核 API 是否已呼叫過 (0.0 或 1.0)
* `obs[4]`: 成本警告比例 (當前消耗成本 / 預算上限)

### Action Space 
`Discrete(4)`
* `Action 0`: 調用文字事實查核 API。
* `Action 1`: 調用智慧網頁爬蟲 (會自動從環境的 `discovered_urls` 緩衝區消耗網址)。
* `Action 2`: 調用以圖搜圖 API。
* `Action 3`: 提早結束 (Early Stop) 並準備生成報告。

### Reward Logic
* **+5.0**: 成功提早結束 (Action 3)。
* **-5.0**: 盲目爬網懲罰 (在沒有查到任何 URL 的情況下直接按 Action 1)。
* **-3.0**: 邏輯錯誤懲罰 (輸入不是圖片，卻硬按 Action 2 查圖)。
* **-2.0**: 重複調用同一工具懲罰。
* **-10.0**: 步數超限 (Truncated)，防止無限迴圈。

### Data Payload 
每次執行 `obs, reward, term, trunc, info = env.step(action)` 後，你可以從 `info['latest_tool_output']` 拿到工具抓回來的 JSON 或純文字。**你需要自己做特徵工程 (Feature Engineering)，把這些文字轉成 Embedding 向量來輔助決策。**

---

## 3. You Need To Do

1. **設計特徵工程**：決定如何把 `info` 裡面的非結構化文字/圖片 URL，轉換成神經網路看得懂的狀態特徵。
2. **訓練模型**：撰寫 `train.py`，掛上 PPO/DQN 演算法開始訓練。
3. **生成報告**：當模型 Inference 決定執行 `Action 3` 結束時，寫一個小腳本，把 `info` 收集到的所有證據打包丟給 LLM (如 ChatGPT)，讓它生成人類閱讀的最終闢謠報告。

---

##  4. 開發與訓練注意事項 (必讀)

### A. 環境變數與 API Key
專案根目錄有一個 `.env.example` 檔案。
請複製一份並重新命名為 `.env`，然後填入你自己的真實金鑰。系統會自動讀取，**不要把 `.env` 檔案 Push 到 Git 上！**
*(前期調整演算法時，可以故意不填 Key，讓系統用 Mock 模式跑，省錢又快。)*

### B. Docker 訓練與模型持久化 (Volume 掛載)
為了避免 Playwright 的瀏覽器相依問題，請務必使用 Docker 訓練。
**注意：** 如果你直接 `docker run`，訓練好的模型會在容器關閉時消失！請務必使用 `-v` 參數將外面的資料夾掛載進去，例如：

```bash
# 建置映像檔
docker build -f docker/Dockerfile -t osint-agent-env .

# 執行訓練並掛載當前目錄 (確保 model.zip 能存回你的電腦)
# Windows PowerShell 語法:
docker run --rm -v ${PWD}:/app osint-agent-env python train.py