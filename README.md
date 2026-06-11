# OSINT 情報收集與事實查核 Agent (Track B)

本專案實作了一個「多工具調用型」的事實查核強化學習 Agent。Agent 能夠自主決定調用文字查核 API、網頁爬蟲、或以圖搜圖 API，並整合多模態證據來判斷假新聞。

## 環境需求

為確保環境可重現性 (Reproducibility) 並解決 Playwright 瀏覽器底層依賴問題，**強烈建議使用 Docker 執行本專案**。
- **作業系統**：Windows / macOS / Linux 均可 (依賴 Docker)
- **軟體需求**：Docker Desktop 或 Docker Engine

## 安裝步驟

1. **複製專案並準備金鑰**
   ```bash
   git clone https://github.com/EricYang938/osint-fact-checker-agent
   cd osint-fact-checker-agent
   cp .env.example .env