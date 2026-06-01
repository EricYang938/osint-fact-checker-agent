import gymnasium as gym
from gymnasium import spaces
import numpy as np
import asyncio

from tools.crawler import NewsCrawler
from tools.apis import FactCheckAPI
# 引入新開發的圖片反查 API
from tools.image_api import ImageSearchAPI

class FactCheckEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps=5):
        super(FactCheckEnv, self).__init__()
        
        self.crawler = NewsCrawler(headless=True)
        self.fact_check_api = FactCheckAPI()
        self.image_api = ImageSearchAPI() # 初始化圖片工具
        
        self.max_steps = max_steps
        self.current_step = 0
        self.total_cost = 0.0
        self.discovered_urls = []
        
        # ── 動作空間擴充為 4 個 ──
        # 0: 調用事實查核 API (處理文字)
        # 1: 調用智慧網頁爬蟲 (抓取網頁細節)
        # 2: 調用以圖搜圖 API (處理影像)
        # 3: 提早結束 (Early Stop)
        self.action_space = spaces.Discrete(4)

        # 狀態向量擴充為 5 維：[步數比例, 文字API已用, 爬蟲已用, 圖片API已用, 成本警告比例]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(5,), dtype=np.float32)
        self.state = np.zeros(5, dtype=np.float32)
        self.current_query = ""
        self.latest_tool_result = {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.total_cost = 0.0
        self.discovered_urls = []
        self.state = np.zeros(5, dtype=np.float32)
        self.latest_tool_result = {}
        self.current_query = options.get("query", "預設可疑訊息") if options else "預設可疑訊息"
        return self._get_obs(), {"msg": "Env Reset Successful", "query": self.current_query}

    def step(self, action):
        self.current_step += 1
        reward = 0.0
        terminated = False
        truncated = False
        
        loop = asyncio.get_event_loop()

        if action == 0:  # 文字事實查核
            if self.state[1] == 1.0: reward -= 2.0
            self.state[1] = 1.0
            self.total_cost += 0.1
            self.latest_tool_result = loop.run_until_complete(
                self.fact_check_api.check_claim(self.current_query)
            )
            if self.latest_tool_result.get("status") == "success":
                for res in self.latest_tool_result.get("results", []):
                    if res.get("url"):
                        self.discovered_urls.append(res["url"])
                        
        elif action == 1:  # 網頁爬蟲
            if self.state[2] == 1.0: reward -= 2.0
            self.state[2] = 1.0
            self.total_cost += 0.3
            if self.discovered_urls:
                target_url = self.discovered_urls[-1] 
                self.latest_tool_result = loop.run_until_complete(
                    self.crawler.fetch_article(target_url)
                )
            else:
                reward -= 5.0
                self.latest_tool_result = {"error": "No URL discovered yet. Call API first."}
                
        elif action == 2:  # 以圖搜圖 API
            if self.state[3] == 1.0: reward -= 2.0
            self.state[3] = 1.0
            self.total_cost += 0.2
            
            # 簡易判斷：如果 Query 是圖片網址才執行，否則給予邏輯懲罰
            if self.current_query.startswith("http"):
                self.latest_tool_result = loop.run_until_complete(
                    self.image_api.search_image(self.current_query)
                )
                # 將圖片來源的網址加入緩衝區，讓 Agent 下一步可以決定是否派爬蟲去爬
                if self.latest_tool_result.get("status") == "success":
                    for res in self.latest_tool_result.get("results", []):
                        if res.get("link"):
                            self.discovered_urls.append(res["link"])
            else:
                reward -= 3.0
                self.latest_tool_result = {"error": "Query is not an image URL. Cannot use Image Search."}
            
        elif action == 3:  # 提早結束
            terminated = True
            reward += 5.0
            
        self.state[0] = self.current_step / self.max_steps
        self.state[4] = min(self.total_cost / 2.0, 1.0)

        if self.current_step >= self.max_steps:
            truncated = True
            reward -= 10.0

        reward -= (self.total_cost * 0.5)

        info = {
            "latest_tool_output": self.latest_tool_result,
            "total_cost": self.total_cost,
            "current_step": self.current_step
        }

        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        return self.state

    def render(self):
        print(f"[Step {self.current_step}] State: {self.state} | Cost: {self.total_cost:.2f}")