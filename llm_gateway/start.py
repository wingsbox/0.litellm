"""
LLM Gateway 启动脚本
===================
单进程 uvicorn，通过信号处理实现 NSSM 正常停止。

停止链路:
  nssm stop → SIGBREAK → os._exit(0) → NSSM 检测 AppExit=Exit → SetServiceStatus(STOPPED)

Windows 服务下 Ctrl+C 无效（stdin=NULL），必须用 os._exit() 才能中断 asyncio.run()。
"""
import sys
import os
import signal
import threading

# Force UTF-8 output (GBK console on Chinese Windows would mangle logs)
if sys.stdout:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr:
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')


def install_signal_handler(server):
    """替换 uvicorn 默认的 SIGINT handler，让 SIGBREAK 也能正常退出"""

    def main_handler(signum, frame):
        if signum == signal.SIGBREAK:
            # NSSM 发 SIGBREAK（Ctrl+Break）——强制退出
            print("[SIGNAL] SIGBREAK received, force exit...", flush=True)
            os._exit(0)
        else:
            # SIGINT (Ctrl+C) — 用于本地交互式启动
            print("[SIGNAL] SIGINT received, stopping...", flush=True)
            server.should_exit = True

    signal.signal(signal.SIGINT, main_handler)
    try:
        signal.signal(signal.SIGBREAK, main_handler)
    except (AttributeError, OSError):
        # SIGBREAK 仅 Windows 可用
        pass


def main():
    # PyInstaller compatibility: use EXE directory for writable files
    if getattr(sys, 'frozen', False):
        script_dir = os.path.dirname(sys.executable)
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 55)
    print("  LLM Gateway — LiteLLM 管理服务")
    print("  Proxy:  http://localhost:4000/v1/chat/completions")
    print("  Admin:  http://localhost:4000/admin")
    print("  Login:  admin / YOUR_ADMIN_PASSWORD")
    print("  DB:     llm_gateway/gateway.db")
    print("=" * 55)

    # 读取 config.json
    config_path = os.path.join(script_dir, "config.json")
    if os.path.exists(config_path):
        import json
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {}
    workers = int(cfg.get("workers", 1))
    host = str(cfg.get("host", "0.0.0.0"))
    port = int(cfg.get("port", 4000))

    if workers > 1:
        print("  WARNING: Workers > 1, cache invalidation disabled")
    print(f"  Workers: {workers}")
    print(f"  Host: {host}  Port: {port}")

    # 单进程 uvicorn（不用 multiprocess 派生，避免残留子进程占端口）
    os.chdir(script_dir)
    import uvicorn
    config = uvicorn.Config(
        "proxy:app",
        host=host,
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(config)

    # 安装信号处理器（必须在 server.run() 之前）
    install_signal_handler(server)

    server.run()


if __name__ == "__main__":
    main()
