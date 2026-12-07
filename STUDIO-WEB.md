# FeatherTalk Studio 網頁版

雙擊 **Start FeatherTalk Studio.cmd**，或在 Codex 開啟 **http://127.0.0.1:18765/**。命令視窗負責運行服務，關閉視窗或按 Ctrl+C 會停止。預設只監聽此電腦的 IPv4 loopback。可附加 --port 18766 或 --projects "D:\Characters" 自訂設定。

### 在 Codex 修改介面

- studio_web/index.html 管理頁面結構、按鈕與文案。
- studio_web/style.css 管理版面、配色與手機尺寸。
- studio_web/app.js 管理表單、進度和預覽。
- studio_server.py 提供 API。修改 Python 後請重新啟動服務。前端檔案直接由本機讀取，存檔並重新整理即可。

### 製作和試播

新專案預設保存在 Documents/FeatherTalk Studio Projects。可用「開啟專案」輸入既有專案資料夾或 project.json 的完整路徑。AI 生圖和 H3 生片沿用同一份 Windows 認證管理員金鑰。若先前用桌面版存過，可直接沿用。已匯入九段影片的專案可以離線訓練。

按「載入示範角色」和「試播示範」，或開啟自己的角色 ZIP 並選 WAV。音訊由瀏覽器播放，畫面由本地 MNN 引擎依音訊時鐘渲染。可排隊播放多個 WAV、停止、匯出 MP4 及 Android 角色 ZIP。

按「暫停」會停止現有工作。再按「生成影片並訓練」會從已儲存的素材、雲端任務與訓練檢查點繼續。頁面重新整理不會停止背景工作。「清空日誌」會清除畫面上已顯示的內容。新訊息會繼續顯示，原始 studio.log 保留在專案資料夾。安裝方式見 README.md。
