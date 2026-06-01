import os
import aiohttp
import asyncio

class ImageSearchAPI:
    def __init__(self, api_key: str = None):
        # 實務上：優先讀取傳入的 key，若無則尋找環境變數 SERPAPI_KEY
        self.api_key = api_key or os.getenv("SERPAPI_KEY")
        self.base_url = "https://serpapi.com/search.json"

    async def search_image(self, image_url: str) -> dict:
        """
        核心方法：調用 SerpApi (Google Lens) 進行以圖搜圖
        """
        # 防呆與保護額度機制：如果沒有 API Key，直接啟動 Mock 模式
        if not self.api_key:
            print(f"⚠️ [System] 未設定 SerpApi Key，啟動 ImageSearchAPI Mock 模式")
            return await self._mock_response(image_url)

        # SerpApi 的 Google Lens 引擎必要參數
        params = {
            "engine": "google_lens",
            "url": image_url,
            "api_key": self.api_key
        }

        async with aiohttp.ClientSession() as session:
            try:
                # 圖片搜尋通常較慢，設定 15 秒 Timeout
                async with session.get(self.base_url, params=params, timeout=15) as response:
                    if response.status == 200:
                        data = await response.json()
                        return self._parse_lens_response(data, image_url)
                    else:
                        return {"error": f"HTTP Error {response.status}", "image_url": image_url}
            except asyncio.TimeoutError:
                return {"error": "API Request Timeout", "image_url": image_url}
            except Exception as e:
                return {"error": f"Request Failed: {str(e)}", "image_url": image_url}

    def _parse_lens_response(self, data: dict, image_url: str) -> dict:
        """
        資料清洗層：萃取視覺相似的來源網頁
        """
        visual_matches = data.get("visual_matches", [])
        if not visual_matches:
            return {"status": "no_match", "image_url": image_url, "results": []}

        results = []
        # 只取前 3 筆最高關聯的來源，避免 Agent 資訊超載 (Token 爆炸)
        for match in visual_matches[:3]:
            results.append({
                "title": match.get("title", "Unknown Title"),
                "source": match.get("source", "Unknown Source"),
                "link": match.get("link", "")
            })

        return {"status": "success", "image_url": image_url, "results": results}

    async def _mock_response(self, image_url: str) -> dict:
        """假資料產生器：在沒有 API Key 時，模擬查到了這張圖片的真實來源"""
        await asyncio.sleep(0.8) # 模擬圖片搜尋的網路延遲
        return {
            "status": "success",
            "image_url": image_url,
            "results": [
                {
                    "title": "(Mock) 網傳照片其實是 2018 年的舊圖",
                    "source": "台灣事實查核中心",
                    "link": "https://tfc-taiwan.org.tw/articles/mock-image-check"
                },
                {
                    "title": "(Mock) Original Source Photo from 2018",
                    "source": "Getty Images",
                    "link": "https://www.gettyimages.com/mock-photo"
                }
            ]
        }

async def main():
    print("--- 圖片反查測試啟動 (無 API Key / Mock 模式) ---")
    mock_api = ImageSearchAPI()
    
    # 假設這是一張假新聞裡附的可疑圖片網址
    suspicious_image_url = "https://example.com/fake_news_image.jpg"
    
    result = await mock_api.search_image(suspicious_image_url)
    
    print("\n--- 查核結果 ---")
    print(f"查詢圖片: {result.get('image_url')}")
    print(f"狀態: {result.get('status')}")
    if result.get('results'):
        for i, res in enumerate(result['results'], 1):
            print(f"來源 {i}: [{res['source']}] {res['title']}")
            print(f"連結: {res['link']}")

if __name__ == "__main__":
    asyncio.run(main())