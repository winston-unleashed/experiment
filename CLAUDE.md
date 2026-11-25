# Winston Laboratory — Claude Code 指引

LLM 權重修改與可解釋性（Mechanistic Interpretability）研究實驗庫。

## 首次 Clone
若 `.git/hooks/pre-commit` 不存在，先依照 `docs/INIT.md` 的「給 Agent 的提示詞」完成 `pre-commit` 環境初始化。不要修改 `.pre-commit-config.yaml`。

## 專案代理（Subagents）
定義於 `.claude/agents/`，內容轉自 Gemini 版的 `.agents/agents/*/agent.md`：

| Agent | 用途 | 可寫入範圍 |
| :--- | :--- | :--- |
| `experimentalist` | Notebook 實驗、權重修改、`src/` 重構、VRAM 管理、實驗歸檔 | `notebooks/`、`src/`、`docs/experiments/` |
| `paper-reader` | 論文閱讀，產出實作導向筆記 | 僅 `docs/references/` |

- 任務符合上表用途時，委派給對應的 subagent，不要在主對話中自行處理。
- 兩者協作時：先由 `paper-reader` 產出 `docs/references/<paper-id>.md`，再由 `experimentalist` 依筆記實作。

## 知識庫
- 開始新實驗前先讀 `docs/experiments/INDEX.md`。
- 需要論文細節時先讀 `docs/references/INDEX.md`，再讀對應的詳情檔。

## 全域禁止事項
- 不得將模型權重（`.safetensors`、`.bin`、`.pt`）、大型資料集、張量快取或未清除輸出的 `.ipynb` 加入 Git（pre-commit 會擋 > 5 MB 檔案並自動 strip notebook 輸出）。
- 長時間任務先用小樣本驗證。

## MCP
`.mcp.json` 設定了 `arxiv` server（需要 `uv` / `uvx`），首次啟動 Claude Code 時需同意啟用。

## 與 Gemini 設定同步
`.agents/`（Gemini）是規範原稿，`.claude/`、`.mcp.json` 是轉換後的副本。修改 agent 規範時兩邊都要更新。
