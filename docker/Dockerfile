# 使用微軟官方提供的 Playwright Python 映像檔，底層就是 Ubuntu 系統，且內建了完整的瀏覽器與系統相依庫
FROM mcr.microsoft.com/playwright/python:v1.43.0-jammy

# 設定容器內的工作目錄
WORKDIR /app

# 複製依賴宣告清單
COPY requirements.txt .

# 升級 pip 並安裝 Python 套件
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 業界實務：微軟官方 Image 已內建瀏覽器二進位檔，但為了確保環境變數路徑正確，進行防禦性驗證
RUN playwright install chromium

# 複製專案所有原始碼到容器中
COPY . .

# 預設執行我們的環境測試腳本
CMD ["python", "test_env.py"]