import asyncio
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError

class NewsCrawler:
    def __init__(self, headless=False):
        self.headless = headless
        # 模擬真實使用者的 User-Agent，降低被基礎反爬機制阻擋的機率
        self.user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )

    async def fetch_article(self, url: str) -> dict:
        """
        核心抓取方法。
        負責啟動瀏覽器、前往目標網址，並根據 Domain 路由到對應的解析器。
        """
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=self.headless)
            context = await browser.new_context(user_agent=self.user_agent)
            page = await context.new_page()

            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                
                # 網域路由 (Domain Routing)
                if "tvbs.com.tw" in url:
                    return await self._parse_tvbs(page, url)
                elif "udn.com" in url:
                    return await self._parse_udn(page, url)
                else:
                    return await self._parse_generic(page, url)

            except PlaywrightTimeoutError:
                return {"error": "Timeout", "url": url}
            except Exception as e:
                return {"error": str(e), "url": url}
            finally:
                await browser.close()

    async def _parse_tvbs(self, page, url) -> dict:
        """TVBS"""
        try:
            # 取標題
            title_element = page.locator('h1').first
            title = await title_element.inner_text() if await title_element.count() > 0 else "No Title"

            # 抓內文
            content_locator = page.locator('#news_detail_div')
            
            if await content_locator.count() > 0:
                raw_content = await content_locator.inner_text()
                content = " ".join(raw_content.split())
            else:
                content = ""

            return {
                "source": "TVBS",
                "title": title,
                "content": content,
                "url": url
            }
        except Exception as e:
            return {"error": f"TVBS Parse Error: {str(e)}", "url": url}

    async def _parse_udn(self, page, url) -> dict:
        """聯合新聞網 (UDN) 專用解析器"""
        try:
            # UDN 的標題通常帶有特定的 class
            title_element = page.locator('h1.article-content__title').first
            # 如果防禦性沒抓到，退而求其次抓第一個 h1
            if await title_element.count() == 0:
                title_element = page.locator('h1').first
                
            title = await title_element.inner_text() if await title_element.count() > 0 else "No Title"

            # UDN 的內文通常包在 section 標籤，class 為 article-content__editor
            content_locator = page.locator('section.article-content__editor')
            
            if await content_locator.count() > 0:
                raw_content = await content_locator.inner_text()
                content = " ".join(raw_content.split())
            else:
                # 備案：有時候 UDN 的結構會變成 article-content__paragraph
                content_locator_alt = page.locator('.article-content__paragraph')
                if await content_locator_alt.count() > 0:
                    raw_content = await content_locator_alt.inner_text()
                    content = " ".join(raw_content.split())
                else:
                    content = ""

            return {
                "source": "UDN",
                "title": title,
                "content": content,
                "url": url
            }
        except Exception as e:
            # 如果出錯，將錯誤訊息回傳，方便 debug
            return {"error": f"UDN Parse Error: {str(e)}", "url": url}
            
    async def _parse_generic(self, page, url) -> dict:
        """通用網頁解析器：遇到未知網域時，暴力提取所有網頁內文段落"""
        try:
            title_element = page.locator('h1').first
            title = await title_element.inner_text() if await title_element.count() > 0 else "Generic Title"

            # 抓取頁面中所有的 p 標籤文字
            paragraphs = await page.locator('p').all_inner_texts()
            content = " ".join([p.strip() for p in paragraphs if p.strip()])

            return {
                "source": "Generic_Web",
                "title": title,
                "content": content if content else "No text content found.",
                "url": url
            }
        except Exception as e:
            return {"error": f"Generic Parse Error: {str(e)}", "url": url}

async def main():
    crawler = NewsCrawler(headless=True)
    
    # # 測試TVBS
    # tvbs_url = "https://news.tvbs.com.tw/politics/3213698?from=pulldownmenu_content_%E6%AF%92%E9%A7%95%E9%80%A3%E7%88%86_%E4%B8%8D%E8%83%BD%E3%80%8C%E4%BE%9D%E6%89%98%E5%86%8D%E6%8B%96%E3%80%8D%E4%BA%86%EF%BC%81%E6%B4%AA%E5%AD%9F%E6%A5%B7%E6%8B%8B%E6%AF%92%E9%A7%95%E9%9E%AD%E5%88%91%E3%80%80%E8%87%B4%E6%AD%BB%E6%9C%80%E9%AB%98%E8%99%95%E6%AD%BB%E5%88%91" # 請替換為任一有效的 TVBS 新聞連結
    # print(f"開始抓取 TVBS: {tvbs_url}")
    # result = await crawler.fetch_article(tvbs_url)
    
    # 測試聯合新聞
    udn_url = "https://udn.com/news/story/6999/9530877?from=udn_ch2_menu_v2_main_index"
    print(f"開始抓取 UDN: {udn_url}")
    result = await crawler.fetch_article(udn_url)

    print("--- 抓取結果 ---")
    print(f"來源: {result.get('source')}")
    print(f"標題: {result.get('title')}")
    print(f"內文長度: {len(result.get('content', ''))} 字")
    print(f"內文預覽: {result.get('content', '')[:100]}...")

if __name__ == "__main__":
    asyncio.run(main())