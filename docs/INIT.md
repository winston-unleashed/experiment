# 專案環境初始化指南

請將以下提示詞複製並貼給你的 AI Coding Agent，讓它自動幫你完成 Git Hook（掛鉤）的環境設定。

## 給 Agent 的提示詞

> 請幫我初始化這個專案的 `pre-commit` 環境，以確保提交（Commit）Jupyter Notebook 時會自動清理輸出結果。請依序執行以下步驟，並根據我目前的作業系統與 Python 環境自動調整指令：
>
> 1. **檢查與安裝 `pre-commit`**：
>    - 先檢查終端機是否已安裝 `pre-commit`（執行 `pre-commit --version`）。
>    - 若未安裝，請優先偵測我系統上可用的套件管理工具（例如 `uv tool install pre-commit`、`pipx install pre-commit`、`brew install pre-commit` 或在專案虛擬環境中使用 `pip install pre-commit`）進行安裝。
> 2. **掛載 Git Hook**：
>    - 確認目前位於專案根目錄（應存在 `.pre-commit-config.yaml`）。
>    - 執行 `pre-commit install` 將設定掛載至本地的 `.git/hooks/pre-commit`。
> 3. **預先下載並驗證**：
>    - 執行 `pre-commit install-hooks`，提前下載 `.pre-commit-config.yaml` 中定義的 `pre-commit-hooks` 與 `nbstripout` 環境。
>    - 確認 `.git/hooks/pre-commit` 檔案已成功建立且無報錯。
>
> **注意事項**：
> - 請勿修改 `.pre-commit-config.yaml` 的內容。
> - 完成後請向我回報安裝方式、使用的 Python 環境路徑，以及驗證結果。
