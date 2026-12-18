# LiteLLM Gateway / LiteLLM 网关

> 基于 LiteLLM + FastAPI 的本地大模型网关：统一 OpenAI 兼容接口、多模型路由与 fallback、API Key 管理、限流、 Web 管理面板，可打包为自包含 Windows EXE（PyInstaller onedir）。
>
> A local LLM gateway built on LiteLLM + FastAPI: unified OpenAI-compatible API, multi-model routing with fallbacks, API key management, rate limiting, a web admin panel, and packaging as a self-contained Windows EXE (PyInstaller onedir).

---

## ⚠️ 安全说明 / Security Notice

**本仓库仅包含源码，不含任何真实 API Key、数据库或日志。**
**This repository contains source code only — NO real API keys, databases, or logs.**

- 所有 `api_key` / `master_key` 已替换为 `YOUR_API_KEY_HERE` / `YOUR_MASTER_KEY_HERE` 占位符。
- 管理凭据已改为环境变量读取（`ADMIN_USER` / `ADMIN_PASS` / `ADMIN_SESSION_SECRET`），默认值均为 `YOUR_...` 占位符。
- 首次使用前请填写自己的密钥与凭据，**请勿将真实 key 提交到任何公开仓库**。
- 以下文件**未被上传**（含敏感数据或体积过大）：`gateway.db`（SQLite，含 API Key）、`*.db.bak`、`logs/`（运行日志）、`llm-gateway-pyinstaller.zip`、`dist/`、`build/`、`build_log.txt`、`stdout.txt`、`stderr.txt`。
- All `api_key` / `master_key` values were replaced with placeholders. Admin credentials now read from environment variables with `YOUR_...` defaults. Fill in your own keys before first use — **never commit real keys**. Databases, logs, build artifacts, and the PyInstaller bundle are intentionally excluded.

---

## 目录结构 / Repository Structure

```
.
├── config.yaml                 # LiteLLM 模型路由配置（已脱敏）/ Model routing config (sanitized)
└── llm_gateway/
    ├── proxy.py                # 核心网关：FastAPI + LiteLLM 路由 / Core gateway
    ├── db.py                   # SQLite 持久化（模型/Key/统计）/ SQLite persistence
    ├── auto_tune.py            # 模型参数自动调优 / Auto model tuning
    ├── import_config.py        # 配置导入工具 / Config import tool
    ├── start.py                # 直接启动入口 / Direct start entry
    ├── config.json             # 启动参数(host/port/workers/log_level)
    ├── build_gateway.spec      # PyInstaller 构建配置 / Build spec
    ├── build.bat               # 构建脚本 / Build script
    ├── install-service.ps1     # Windows 服务安装(NSSM) / Service install
    ├── start-service.bat / stop-service.bat / restart-service.ps1 / run-service.bat
    ├── README.md               # 原部署说明 / Original deployment notes
    ├── static/                 # 前端样式 / Frontend assets
    └── templates/              # Web 管理面板模板 / Admin panel templates
```

---

## 功能 / Features

- **OpenAI 兼容代理**：`/v1/chat/completions` 等标准接口 / OpenAI-compatible proxy endpoints
- **多模型路由**：`simple-shuffle` 策略 + `rpm/tpm` 限流 + fallback 链 / Multi-model routing with rate limits and fallbacks
- **本地 + 云端混合**：Ollama 本地模型、OpenAI 兼容端点、OpenRouter 等 / Hybrid local (Ollama) + cloud models
- **API Key 管理**：Web 面板创建/启停/删除虚拟 Key / Virtual key management via web panel
- **管理后台**：`/admin` 面板（模型、Key、统计、日志、Provider 配置）/ Admin dashboard
- **统计与调优**：请求统计、自动调优 / Request stats and auto-tuning
- **自包含部署**：PyInstaller 打包，无需预装 Python / Self-contained EXE, no Python needed

---

## 快速开始 / Quick Start

### 源码运行 / Run from source
```bash
# 1. 安装依赖 / install deps
pip install litellm fastapi uvicorn jinja2 httpx pydantic psutil pyyaml

# 2. 填写 config.yaml 中的 api_key / master_key
#    fill in api_key / master_key in config.yaml

# 3. 设置管理凭据 / set admin credentials
export ADMIN_USER=your_user
export ADMIN_PASS=your_pass
export ADMIN_SESSION_SECRET=your_secret

# 4. 启动 / start
python llm_gateway/start.py
```

访问 / Access:
- Proxy API: `http://localhost:4000/v1/chat/completions`
- Admin 面板 / Admin panel: `http://localhost:4000/admin`

### 打包为 EXE / Build EXE
```bat
cd llm_gateway
build.bat
```
产物为 onedir 目录 `dist/llm-gateway/`（未上传）。详见 `llm_gateway/README.md` 与 `build_gateway.spec`。
Output is the onedir folder `dist/llm-gateway/` (not uploaded). See `llm_gateway/README.md` and `build_gateway.spec`.

---

## 配置 / Configuration

`config.yaml` 定义模型列表与路由策略，每个模型含 `model_name`、`litellm_params`（`model` / `api_base` / `api_key` / `rpm`）。`general_settings.master_key` 为管理主密钥。
`config.yaml` defines the model list and routing strategy; each model has `model_name` and `litellm_params` (`model` / `api_base` / `api_key` / `rpm`). `general_settings.master_key` is the admin master key.

`config.json` 定义启动参数：`host` / `port` / `workers` / `log_level`。
`config.json` defines startup params: `host` / `port` / `workers` / `log_level`.

---

## 依赖 / Dependencies

Python 3.11+, litellm, fastapi, uvicorn, jinja2, httpx, pydantic, psutil, PyYAML（EXE 已自包含 / bundled in EXE）。Windows 服务依赖 NSSM。

---

## 修订 / Revision

2026-12-19
