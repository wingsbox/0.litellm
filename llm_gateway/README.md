# LLM Gateway (PyInstaller EXE)

自包含 EXE 包：单文件夹部署，无需预装 Python / pip。

## 目录结构
```
llm-gateway/
  llm-gateway.exe        # 主程序（PyInstaller onedir）
  _internal/             # 打包的 Python 依赖（litellm, fastapi, uvicorn 等）
  logs/                  # 运行时日志（首次启动自动创建）
  install-service.ps1    # Windows 服务安装脚本
  start-service.bat      # 交互式启动
  stop-service.bat       # 停止服务
  restart-service.ps1    # 重启服务
```

## 快速开始

### 1. 直接运行（开发/测试）
```bat
llm-gateway.exe
```
启动后访问：
- Proxy API: `http://localhost:4000/v1/chat/completions`
- Admin 面板: `http://localhost:4000/admin`
- 默认登录: `admin / YOUR_ADMIN_PASSWORD`

### 2. 安装为 Windows 服务（生产环境）
1. 以管理员身份打开 PowerShell
2. 进入 EXE 目录
3. 执行：
```powershell
powershell -ExecutionPolicy Bypass -File .\install-service.ps1
```
4. 按提示启动服务

### 服务管理命令
```bat
nssm start LiteLLMGateway
nssm stop LiteLLMGateway
nssm restart LiteLLMGateway
nssm status LiteLLMGateway
nssm remove LiteLLMGateway confirm   # 卸载服务
```

## 配置

首次启动后会在 EXE 同级目录生成：
- `gateway.db` — SQLite 数据库（模型、Key、Fallback、统计）
- `config.json` — 启动参数（host、port、workers、log_level）

可编辑 `config.json` 修改端口/工作进程数后重启服务。

## 数据目录

| 文件/目录 | 位置 | 说明 |
|-----------|------|------|
| `gateway.db` | EXE 同级 | 所有持久化数据（模型配置、API Key、统计、auto_tune） |
| `logs/service.log` | EXE 同级/logs | NSSM 捕获的 stdout/stderr |
| `templates/`, `static/` | EXE 同级 | 打包在 `_internal/` 内，运行时读取 |

## 依赖

EXE 已自包含全部 Python 依赖，无需手动安装。
若需从源码构建，参见 `build_gateway.spec` 和 `build.bat`。

### 构建环境依赖（开发用）
- Python 3.11+
- PyInstaller ≥ 6.x
- 源码依赖：litellm, fastapi, uvicorn, jinja2, httpx, pydantic, psutil, PyYAML

## 卸载

```powershell
# 1. 停止并移除服务
nssm stop LiteLLMGateway
nssm remove LiteLLMGateway confirm

# 2. 删除目录（含 gateway.db 和 logs）
Remove-Item -Recurse -Force .\llm-gateway
```

## 常见问题

**Q: 启动失败，端口被占用？**
A: 修改 `config.json` 中的 `port`，或删除占用端口的进程。

**Q: NSSM 安装失败？**
A: 确认已安装 NSSM 且在 PATH 中。安装命令：`winget install nssm`。

**Q: 日志在哪里？**
A: `.\logs\service.log`（EXE 同级目录下）。
