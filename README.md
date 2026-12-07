# 數字人訓練 · FeatherTalk Studio Web

Windows 本地網頁工具。匯入素材，或透過矽基流動生成角色圖與 MiniMax-H3 短片，再訓練 FeatherTalk 模型。可在瀏覽器播放新 WAV，並匯出 MP4 與 Android 角色包。

## 安裝與啟動

需要 Windows x64、Python 3.12 x64 和 Git。在 PowerShell 執行：

```powershell
git clone https://github.com/findziliao/feathertalk-train-web.git
cd feathertalk-train-web
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe setup_studio.py
& .\'Start FeatherTalk Studio.cmd'
```

安裝會在同層建立固定版本的 FeatherTalk，下載到 `work/` 的 SyncNet 權重會核對 SHA-256，並在本機匯出通用 FeatherHuBERT MNN。已有同層 FeatherTalk 的情況下，安裝程式會檢查版本後套用 Windows 路徑修正。[FeatherTalk](https://github.com/anliyuan/FeatherTalk) · [SyncNet](https://github.com/joonson/syncnet_python)

開啟 [http://127.0.0.1:18765/](http://127.0.0.1:18765/)。只使用本機影片時，準備九段素材後按「重新訓練」。使用雲端生圖或生片時，在網頁的「API 設定」輸入矽基流動金鑰。金鑰保存於 Windows 認證管理員。

## 開發

在 Codex 開啟 localhost 預覽，編輯 `studio_web/` 下的 HTML、CSS、JavaScript，存檔並重新整理。修改 Python 後重啟服務。[操作說明](STUDIO-WEB.md)

此倉庫提供原始碼與安裝流程。角色圖片、影片、模型權重、實際專案、工作日誌與可攜執行環境存放在本機。若已有角色包，可直接用「開啟角色 ZIP」試播。
