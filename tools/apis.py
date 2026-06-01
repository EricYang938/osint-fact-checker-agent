import os
import aiohttp
import asyncio

class FactCheckAPI:
    def __init__(self, api_key: str = None):
        # 實務上：優先讀取程式碼傳入的 key，若無則去作業系統環境變數找
        self.api_key = api_key or os.getenv("GOOGLE_FACT_CHECK_API_KEY")
        self.base_url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    async def check_claim(self, query: str) -> dict:
        """
        核心方法：調用 Google Fact Check API 查詢特定言論或關鍵字
        """
        # 防呆與備援機制：如果沒有 API Key，直接啟動 Mock 模式
        if not self.api_key:
            print(f" [System] 未設定 API Key，啟動 FactCheckAPI Mock 模式 (Query: {query})")
            return await self._mock_response(query)

        params = {
            "query": query,
            "key": self.api_key,
            "languageCode": "zh-TW"  # 鎖定繁體中文語境，提高台灣新聞查核準確率
        }

        async with aiohttp.ClientSession() as session:
            try:
                # 設定 10 秒 Timeout，防止 API 伺服器無回應卡死 Agent
                async with session.get(self.base_url, params=params, timeout=10) as response:
                    if response.status == 200:
                        data = await response.json()
                        return self._parse_google_response(data, query)
                    else:
                        return {"error": f"HTTP Error {response.status}", "query": query}
            except asyncio.TimeoutError:
                return {"error": "API Request Timeout", "query": query}
            except Exception as e:
                return {"error": f"Request Failed: {str(e)}", "query": query}

    def _parse_google_response(self, data: dict, query: str) -> dict:
        """
        資料清洗層：
        Google API 回傳的 JSON 結構非常龐大，Agent 不需要這麼多雜訊。
        我們在這裡萃取「最重要的欄位」，轉化為標準格式。
        """
        claims = data.get("claims", [])
        if not claims:
            # 查無資料，這對 RL Agent 來說也是一種極重要的 State
            return {"status": "no_data", "query": query, "results": []}

        results = []
        # 只取前 3 筆最相關的查核結果，控制 Token 數量與運算成本
        for claim in claims[:3]: 
            review = claim.get("claimReview", [{}])[0]
            results.append({
                "claim": claim.get("text", "Unknown Claim"),               # 被查核的說法
                "claimant": claim.get("claimant", "Unknown"),              # 說出這句話的人
                "publisher": review.get("publisher", {}).get("name", ""),  # 查核機構 (如 MyGoPen)
                "rating": review.get("textualRating", "Unknown"),          # 判定結果 (如 錯誤、部分錯誤)
                "url": review.get("url", "")                               # 查核報告連結
            })

        return {"status": "success", "query": query, "results": results}

    async def _mock_response(self, query: str) -> dict:
        """假資料產生器：在沒有 API Key 的情況下維持系統運作"""
        await asyncio.sleep(0.5) # 模擬網路延遲
        return {
            "status": "success",
            "query": query,
            "results": [
                {
                    "claim": f"{query} 相關的傳言",
                    "claimant": "網路謠言 / 社群平台",
                    "publisher": "台灣事實查核中心 (Mock)",
                    "rating": "錯誤 (Mock)",
                    "url": "https://tfc-taiwan.org.tw/"
                }
            ]
        }

async def main():
    # 測試情境 1：沒有 API Key 的 Mock 模式
    print("--- 測試啟動 (無 API Key) ---")
    mock_api = FactCheckAPI()
    result1 = await mock_api.check_claim("吃普拿疼會殘留在體內五年")
    print(result1)
    
    print("\n--- 測試啟動 (有 API Key) ---")
    # 測試情境 2：如果你剛好有申請 Google API Key，可以貼在這裡測試真實連線
    # 如果沒有，請保持空字串，它一樣會跑 Mock 模式
    REAL_API_KEY = "" 
    
    if REAL_API_KEY:
        real_api = FactCheckAPI(api_key=REAL_API_KEY)
        result2 = await real_api.check_claim("吃普拿疼會殘留在體內五年")
        print(f"真實 API 查核結果數量: {len(result2.get('results', []))}")
        if result2.get('results'):
            print(f"判定結果: {result2['results'][0]['rating']}")
    else:
        print("未提供真實 API Key，略過真實連線測試。")

if __name__ == "__main__":
    asyncio.run(main())