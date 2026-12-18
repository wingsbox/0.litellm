"""
LLM Gateway — LiteLLM 管理服务
===============================
- 4 线程 uvicorn 启动
- 前端 Web 管理界面（API Key / 上游 Provider / Fallback）
- OpenAI 兼容 /v1/chat/completions Proxy
- 请求日志 + 限流
"""
import os
import sys
import json
import time
import threading
import traceback
import logging
from pathlib import Path
from typing import Optional, AsyncGenerator

import datetime
from fastapi import FastAPI, Request, HTTPException, Depends, Query, Form, Response


# ── 实时 Fallback 事件追踪 ──
# 每次 fallback 发生记录 {primary, fallback, ts}，前端轮询展示 --> 箭头
_fallback_events = []  # list[dict]
_fallback_events_lock = threading.Lock()


def _record_fallback_event(primary_model: str, fallback_model: str, success_model: str = ""):
    """记录一次 fallback 事件，供前端轮询（箭头动画）。"""
    with _fallback_events_lock:
        now = time.time()
        global _fallback_events
        _fallback_events = [e for e in _fallback_events if now - e["ts"] < 10]
        _fallback_events.append({
            "primary": primary_model,
            "fallback": fallback_model,
            "ts": now,
        })



# ── 虚拟模型成员事件追踪（成功=绿，失败=红）──
_virtual_member_events = []  # list[dict] {virtual_id, provider_id, status, ts}
_virtual_member_events_lock = threading.Lock()


def _record_virtual_member_event(virtual_id: int, provider_id: int, status: str):
    """记录虚拟模型成员成功/失败事件，前端轮询显示颜色。

    事件保留 30 秒，便于前端在请求高峰间隙也能看到最近一次结果。
    """
    with _virtual_member_events_lock:
        now = time.time()
        global _virtual_member_events
        _virtual_member_events = [e for e in _virtual_member_events if now - e["ts"] < 30]
        _virtual_member_events.append({
            "virtual_id": virtual_id,
            "provider_id": provider_id,
            "status": status,
            "ts": now,
        })


def _extract_virtual_id(kwargs: dict, pid: int | None = None) -> int | None:
    """从 kwargs 的 model_info 中提取 virtual_id。

    litellm Router 内部可能不把自定义的 virtual_id 字段透传到回调 kwargs。
    因此先尝试从 model_info 提取，失败则用 provider_id 从 DB 反查。
    """
    # 1. 尝试从 model_info 直接提取
    for key in ("metadata", "litellm_metadata"):
        meta = kwargs.get(key) or {}
        if isinstance(meta, dict):
            mi = meta.get("model_info")
            if isinstance(mi, dict):
                vid = mi.get("virtual_id")
                if vid is not None:
                    return int(vid)
    # 2. Fallback: 用 provider_id 从 DB 反查 virtual_id
    #    model_info 为 None 时 _extract_provider_id 也返回 None，
    #    所以优先用外部传入的 pid（已通过 _provider_id_by_model_name 解析）
    if pid is None:
        pid = _extract_provider_id(kwargs)
    if pid is not None:
        try:
            from db import list_virtual_models
            vms = list_virtual_models()
            for vm in vms:
                if not vm.get("enabled"):
                    continue
                for m in vm.get("members", []):
                    if m.get("enabled", 1) and m.get("provider_id") == pid:
                        return vm["id"]
        except Exception:
            pass
    return None

# ── 实时成功事件追踪（绿圈）──
_success_events = []  # list[dict]  {model_name, ts}
_success_events_lock = threading.Lock()


def _record_success_event(model_name: str):
    """记录一次 200 OK 成功调用，供前端显示绿圈。"""
    with _success_events_lock:
        now = time.time()
        global _success_events
        _success_events = [e for e in _success_events if now - e["ts"] < 10]
        _success_events.append({"model": model_name, "ts": now})


from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn
import jinja2
import httpx

# ★ 关键：必须在 import litellm 之前设置，控制 litellm 内部日志级别
os.environ.setdefault("LITELLM_LOG", "ERROR")  # 压制 cost map fetch / register_model 等 WARNING/INFO
import litellm  # 顶层导入

# 立即清理 litellm 库自带的 handler + propagate，避免 import 时日志双份
_lite_fmt = "%(asctime)s - %(name)s:%(levelname)s: %(filename)s:%(lineno)d - %(message)s"
for _name in ["LiteLLM", "LiteLLM Proxy", "LiteLLM Router", "litellm"]:
    _lg = logging.getLogger(_name)
    _lg.handlers.clear()
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(_lite_fmt, datefmt="%H:%M:%S"))
    _lg.addHandler(_h)
    _lg.setLevel(logging.INFO)
    _lg.propagate = False

# ── 确保项目根在 sys.path ──
# PyInstaller compatibility: bundled resources (templates, static) come from _MEIPASS;
# writable data (db, config, logs) goes next to the EXE.
if getattr(sys, 'frozen', False):
    _BUNDLE_DIR = Path(sys._MEIPASS)  # PyInstaller temp extraction
    _APP_DIR = Path(sys.executable).parent  # EXE directory (writable)
else:
    _BUNDLE_DIR = Path(__file__).parent
    _APP_DIR = Path(__file__).parent
ROOT = _BUNDLE_DIR  # for templates/static resolution
sys.path.insert(0, str(ROOT))

from db import (
    init_db,
    create_api_key, list_api_keys, update_api_key, delete_api_key, validate_api_key,
    create_provider, list_providers, update_provider, delete_provider,
    list_fallbacks, set_fallback, delete_fallback, toggle_fallback, list_enabled_fallbacks,
    add_log, list_logs, clear_logs,
    get_stats_summary, get_stats_by_key, get_stats_hourly, get_stats_by_model, get_stats_by_actual_model,
    init_upstream_status, update_upstream_status, refresh_upstream_status_label, list_upstream_status, get_upstream_summary,
    create_virtual_model, list_virtual_models, get_virtual_model, update_virtual_model, delete_virtual_model,
    set_virtual_model_members, list_virtual_model_members,
    get_setting, set_setting,
    create_provider_resource, list_provider_resources, get_provider_resource,
    update_provider_resource, delete_provider_resource,
    create_resource_preset, list_resource_presets, get_resource_preset,
    update_resource_preset, delete_resource_preset,
    pause_virtual_member, get_active_pauses, clear_member_pause, is_member_paused, any_pauses_expired,
    sync_member_enabled_with_provider,
    rotate_virtual_member_to_end,
)
from auto_tune import init_auto_tune, record_failure, record_success, get_all_auto_tune, reset_auto_tune

# ── FastAPI 应用 ──
app = FastAPI(
    title="LLM Gateway Admin",
    description="LiteLLM 托管管理前端 + Proxy",
    version="1.0.0",
)


@app.get("/admin/fallbacks/recent-events")
async def admin_fallback_recent_events(request: Request):
    """返回最近 10 秒内的 fallback 事件（用于前端轮询）。"""
    _require_admin(request)
    with _fallback_events_lock:
        now = time.time()
        events = [e for e in _fallback_events if now - e["ts"] < 10]
    return events


@app.get("/admin/success-events")
async def admin_success_recent_events(request: Request):
    """返回最近 10 秒内的成功事件（用于前端绿圈轮询）。"""
    _require_admin(request)
    with _success_events_lock:
        now = time.time()
        events = [e for e in _success_events if now - e["ts"] < 10]
    return events


@app.get("/admin/virtual-member-status")
async def admin_virtual_member_status(request: Request):
    """返回最近 10 秒内的虚拟模型成员状态事件（前端轮询用）。"""
    _require_admin(request)
    with _virtual_member_events_lock:
        now = time.time()
        events = [e for e in _virtual_member_events if now - e["ts"] < 10]
    # Add pause info
    pauses = get_active_pauses()
    for p in events:
        key = f"{p['virtual_id']}:{p['provider_id']}"
        if key in pauses:
            p["paused"] = True
            p["pause_until"] = pauses[key]["pause_until"]
            p["consecutive_429s"] = pauses[key]["consecutive_429s"]
    return JSONResponse(events)



# ── 路由信息提取 ──
def _extract_routing(response, requested_model: str = "") -> dict:
    """从 litellm Router 响应中提取实际路由信息"""
    try:
        result = {}
        # 从 response.model 获取实际模型名
        if isinstance(response, dict):
            result["response_model"] = response.get("model", "")
        else:
            result["response_model"] = getattr(response, "model", "")
        # 检测是否 fallback（实际模型与请求模型不同）
        if requested_model and result.get("response_model"):
            if result["response_model"] != requested_model:
                result["fallback_count"] = 1
                # 记录 fallback 事件用于前端展示
                _record_fallback_event(requested_model, result["response_model"])
            else:
                result["fallback_count"] = 0
        # 尝试从 _hidden_params 获取上游信息
        if isinstance(response, dict):
            hp = response.get("_hidden_params", {}) or {}
        else:
            hp = getattr(response, "_hidden_params", {}) or {}
        if hp:
            result["actual_model"] = hp.get("model", "")
            result["actual_base"] = hp.get("api_base", "")
        # 通过 routing 判断是否 fallback 成功（原模型 429 → fallback 到其他模型）
        if requested_model and result.get("response_model") and result["response_model"] != requested_model:
            # 注意：routing 里存储的是"实际响应模型"，此处需要在调用方用 request_logs.routing 判断
            pass
        return result
    except Exception:
        return {}

# ── AutoTune 全局回调：每个上游尝试独立统计（成功加 / 失败减）──
# 覆盖完整 fallback 链：glm 429 → fallback deepseek → fallback flash-lite，
# 每个模型各自 record_success / record_failure，互不干扰

def _extract_provider_id(kwargs: dict) -> int | None:
    """从 litellm kwargs 的 metadata.model_info 中直接读 provider_id。
    注意：fallback 时 kwargs 会被 fallback 目标覆盖，所以 model_info.provider_id 会变成
    实际尝试的 deployment（对 failure 不适用，对 success 准确）。
    """
    for key in ("metadata", "litellm_metadata"):
        meta = kwargs.get(key) or {}
        if isinstance(meta, dict):
            mi = meta.get("model_info")
            if isinstance(mi, dict):
                pid = mi.get("provider_id")
                if pid is not None:
                    return int(pid)
    return None


def _extract_client_model(kwargs: dict) -> str | None:
    """从 litellm kwargs 中提取实际调用的 deployment model_name（用于日志显示）。
    Router 在 metadata 里存 deployment_model_name（即 providers.model_name），可精确区分同名 litellm_model。
    注意：fallback 时 kwargs 会被 fallback 目标覆盖，model_group 始终保留原始客户端请求名。
    """
    for key in ("metadata", "litellm_metadata"):
        meta = kwargs.get(key) or {}
        if isinstance(meta, dict):
            dmn = meta.get("deployment_model_name")
            if dmn:
                return str(dmn)
            mg = meta.get("model_group")
            if mg:
                return str(mg)
    return None


def _extract_model_group(kwargs: dict) -> str | None:
    """从 kwargs 中提取客户端原始请求的 model_group（不会被 fallback 覆盖）。"""
    for key in ("metadata", "litellm_metadata"):
        meta = kwargs.get(key) or {}
        if isinstance(meta, dict):
            mg = meta.get("model_group")
            if mg:
                return str(mg)
    return None


def _provider_id_by_model_name(model_group: str) -> int | None:
    """按模型名匹配 provider_id。
    优先级：model_name 精确匹配 > litellm_model 精确匹配 > model_name 后缀匹配 > litellm_model 去前缀匹配
    """
    try:
        providers = list_providers()
        # 1) model_name 精确匹配（最可靠）
        for p in providers:
            if model_group == p["model_name"]:
                return p["id"]
        # 2) litellm_model 精确匹配
        for p in providers:
            if model_group == p["litellm_model"]:
                return p["id"]
        # 3) litellm_model 去掉 provider 前缀后精确匹配
        #    例：model_group="deepseek-v4-flash", litellm_model="deepseek/deepseek-v4-flash" → 去前缀匹配
        for p in providers:
            lm = p["litellm_model"] or ""
            if "/" in lm:
                suffix = lm.split("/", 1)[1]
                if model_group == suffix:
                    return p["id"]
        # 4) model_name 后缀匹配（litellm 内部截断 model 名时的 fallback）
        for p in providers:
            mn = p["model_name"] or ""
            if mn and model_group and mn.endswith(model_group):
                return p["id"]
        return None
    except Exception:
        return None



def _safe_latency_ms(start_time, end_time) -> int:
    """安全计算延迟毫秒数，兼容 datetime/timedelta/float/None 等混合类型"""
    try:
        if end_time is None or start_time is None:
            return 0
        # 如果 end_time 本身就是 timedelta（表示已计算好的差值）
        if hasattr(end_time, 'total_seconds') and not hasattr(end_time, 'replace'):
            return max(0, int(end_time.total_seconds() * 1000))
        # 如果 start_time 是 timedelta 且 end_time 是 datetime → end_time - start_time = datetime → 无 total_seconds
        # 统一转换为 datetime 后做差
        if hasattr(end_time, 'replace') and not hasattr(start_time, 'replace'):
            # end_time is datetime, start_time is timedelta → 直接用 end_time（start_time 当作 elapsed）
            return 0
        # 两个都是 datetime → 正常差值
        if hasattr(end_time, 'replace') and hasattr(start_time, 'replace'):
            diff = end_time - start_time
            return max(0, int(diff.total_seconds() * 1000))
        # 两个都是 timedelta → 相减后 total_seconds
        if hasattr(end_time, 'total_seconds') and hasattr(start_time, 'total_seconds'):
            diff = end_time - start_time
            return max(0, int(diff.total_seconds() * 1000))
        # 兜底: 都尝试 total_seconds 差值
        if hasattr(end_time, 'total_seconds') and hasattr(start_time, 'total_seconds'):
            return max(0, int((end_time.total_seconds() - start_time.total_seconds()) * 1000))
        # 都可能是 float
        if isinstance(end_time, (int, float)) and isinstance(start_time, (int, float)):
            return max(0, int((end_time - start_time) * 1000))
        return 0
    except Exception:
        return 0


class AutoTuneCallback(litellm.CustomLogger):
    """litellm CustomLogger：每次上游调用（含 fallback 链中每个尝试）触发

    关键：litellm fallback 时复用同一个 kwargs 对象，metadata 会被 fallback 目标覆盖。
    - model_group: 始终是客户端原始请求名（深拷贝，不被 fallback 覆盖）→ 用于 failure
    - model_info.provider_id: 会被覆盖为实际尝试的 deployment → 用于 success（准确）
    """

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            pid = _extract_provider_id(kwargs)
            mg = _extract_client_model(kwargs) or kwargs.get("model", "")
            original_mg = _extract_model_group(kwargs) or ""
            if not pid:
                mg2 = original_mg or mg
                pid = _provider_id_by_model_name(mg2)
                mg = mg2
            if pid:
                record_success(pid)
                # ★ 同步更新 upstream_status 调用计数（record_success 只管 RPM 调优）
                _latency_ms = _safe_latency_ms(start_time, end_time)
                update_upstream_status(int(pid), 'ok', '', '', _latency_ms)
                # 虚拟模型成员成功追踪 - 仅在非 fallback 时记录（箭头仅显示原始请求）
                # 用 pid 查 DB 拿真实 model_name（如 deepseek-v4-flash-133 而非 deepseek-v4-flash）
                try:
                    providers = list_providers()
                    provider_by_pid = {p["id"]: p["model_name"] for p in providers}
                    success_model_name = provider_by_pid.get(pid) or mg
                except Exception:
                    success_model_name = mg
                # Fallback 检测：如果原始请求模型 ≠ 实际成功模型，说明发生了 fallback。
                if original_mg and original_mg != mg:
                    try:
                        from db import list_enabled_fallbacks
                        # 为被跳过的 primary 模型的所有 VM 成员补记 failure 事件
                        # litellm 报 "no healthy deployments" 时不发起请求，failure 回调不触发，
                        # 这里在 success 回调中补记，确保前端能显示红灯/黄灯。
                        from db import list_virtual_models as _lvm2
                        for _vm in _lvm2():
                            if _vm["name"] == original_mg and _vm.get("enabled"):
                                for _m in _vm.get("members", []):
                                    if _m.get("enabled", 1) and _m.get("provider_enabled", 1):
                                        _record_virtual_member_event(_vm["id"], _m["provider_id"], "failure")
                                        print(f"[FB-FAIL] {original_mg} vid={_vm['id']} pid={_m['provider_id']} (skipped, no healthy deployments)")
                                break

                        # fallback 箭头 + 成功事件
                        for f in list_enabled_fallbacks():
                            if f["primary_model"] == original_mg:
                                # 箭头事件
                                _record_fallback_event(original_mg, f["fallback_model"])
                                # 绿圈：fallback 表里的名字 AND 实际成功的 provider 名字 都记录
                                # 因为 Router 可能路由到同名不同 key 的 provider（如 -133 和 非-133）
                                _record_success_event(f["fallback_model"])
                                _record_success_event(success_model_name)
                                print(f"[FB-EVENT] {original_mg} -> {f['fallback_model']} (actual={success_model_name})")
                                break
                    except Exception as ex2:
                        print(f"[FB-EVENT] ERROR: {ex2}")
                else:
                    # 非 fallback 的普通成功 - 记录虚拟模型成员事件（箭头仅显示原始请求）
                    vid = _extract_virtual_id(kwargs, pid=pid)
                    if vid is not None:
                        _record_virtual_member_event(vid, int(pid), "success")
                    _record_success_event(success_model_name)
                    print(f"[AUTO-TUNE-CB] success: model={original_mg or mg} pid={pid} (provider={success_model_name})")
            else:
                print(f"[AUTO-TUNE-CB] success: model={original_mg or mg} pid=None")
        except Exception as ex:
            print(f"[AUTO-TUNE-CB] success ERROR: {ex}")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        # 失败记录已统一改由 Router.async_deployment_callback_on_failure 处理
        # （该回调对 fallback 链中每个失败的 deployment 都会触发，能拿到正确的 provider_id）。
        # CustomLogger 的 failure 只在整条链最终失败时触发一次，且 fallback 后 metadata
        # 已被覆盖，无法区分原始 deployment，故此处不再 record_failure，避免重复计次。
        try:
            mg = _extract_model_group(kwargs) or kwargs.get("model", "")
            print(f"[AUTO-TUNE-CB] failure(final): model={mg} (recorded via deployment_callback)")
        except Exception:
            pass

    # async 版本 — litellm Router 实际调用的是 async 方法
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.log_success_event(kwargs, response_obj, start_time, end_time)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.log_failure_event(kwargs, response_obj, start_time, end_time)


# ── 每个 deployment 失败都会触发的 per-attempt 回调 ──
# litellm 的 CustomLogger.log_failure_event 只在「整条 fallback 链最终失败」时触发一次，
# 且 fallback 后 kwargs 的 metadata 已被覆盖为 fallback 目标，无法区分原始 deployment。
# 因此失败的 record_failure 必须挂到 litellm._async_failure_callback —— 该列表对 fallback
# 链中【每个失败的 deployment】都会触发，且此时该 deployment 的 model_info.provider_id
# 仍指向它自己（尚未被 fallback 覆盖）。
# 关键：Router 内部按 model_info.id (= litellm 生成的 _model_id, 含 api_key 哈希) 做
# RPM/TPM 限流，不同 key 的 provider 限流器天然隔离；此处只负责正确归因。
async def _auto_tune_dep_failure(kwargs, completion_response, start_time, end_time):
    try:
        lp = kwargs.get("litellm_params", {}) or {}
        mi = lp.get("model_info", {}) or {}
        pid = mi.get("provider_id")
        if pid is None:
            pid = mi.get("original_model_id")
        # 提取当前失败的 deployment 的 model_name
        failed_model = _extract_client_model(kwargs) or kwargs.get("model", "")
        if pid is not None:
            # Virtual member failure tracking + 429 pause + sequential rotate
            vid = _extract_virtual_id(kwargs, pid=pid)
            if vid is not None:
                _record_virtual_member_event(vid, int(pid), "failure")
                e_str = str(kwargs.get("exception", "") or "").lower()
                is_429 = '429' in e_str or 'rate' in e_str or 'limit' in e_str
                if is_429:
                    try:
                        cnt = pause_virtual_member(vid, int(pid), 180)
                        dur = 180
                        print(f"[VM-PAUSE] vid={vid} pid={pid} 429#{cnt} paused {dur}s")
                    except Exception as ex_pause:
                        print(f"[VM-PAUSE] ERROR: {ex_pause}")
                    # 递进旋转：将 429 的 provider 移至队列末尾
                    try:
                        from db import get_virtual_model_by_id, rotate_virtual_member_to_end
                        vm = get_virtual_model_by_id(vid)
                        if vm and vm.get("strategy") == "sequential_429_rotate":
                            rotate_virtual_member_to_end(vid, int(pid))
                            print(f"[ROTATE] vid={vid} pid={pid} -> moved to end (strategy=sequential_429_rotate)")
                            # 触发 Router 重建，使新 sort_order 立即生效
                            global _litellm_router, _router_created_at
                            _litellm_router = None
                            _router_created_at = time.time()
                            print(f"[ROTATE] Router invalidated, will rebuild on next request")
                    except Exception as ex_rot:
                        print(f"[ROTATE] ERROR: {ex_rot}")
            e = kwargs.get("exception", "") or ""
            ft = "tpm" if ("tpm" in str(e).lower() or "token" in str(e).lower()) else "rpm"
            record_failure(int(pid), ft, str(e)[:500])
            # ★ 同步更新 upstream_status 调用计数（record_failure 只管 RPM 调优）
            _err_code = _infer_error_code(Exception(str(e))) if e else ft
            _err_status = _infer_error_status(Exception(str(e))) if e else ft
            _latency_ms = _safe_latency_ms(start_time, end_time)
            update_upstream_status(int(pid), _err_status, str(e)[:500], _err_code, _latency_ms)
            print(f"[AUTO-TUNE-DEP] failure pid={pid} type={ft} failed_model={failed_model!r}")
        # 记录 fallback 事件：用 pid 查 DB 拿真实 model_name，再匹配 fallback 表
        try:
            from db import list_fallbacks
            providers = list_providers()
            provider_by_pid = {p["id"]: p["model_name"] for p in providers}
            # 优先用 DB 查到的 provider model_name（最准确），fallback 到 kwargs 里的
            fb_primary = provider_by_pid.get(pid) or failed_model
            for f in list_fallbacks():
                if f["primary_model"] == fb_primary and f.get("enabled", 1):
                    _record_fallback_event(fb_primary, f["fallback_model"])
                    print(f"[FB-EVENT] {fb_primary} -> {f['fallback_model']} (via pid={pid})")
                    break
        except Exception:
            pass
    except Exception as ex:
        print(f"[AUTO-TUNE-DEP] ERROR {ex}")


def _register_dep_failure_callback():
    """把 _auto_tune_dep_failure 幂等注册到 litellm._async_failure_callback
    （按函数身份去重，避免 Router 多次重建时重复注册导致 record_failure 计次翻倍）。"""
    if not isinstance(litellm._async_failure_callback, list):
        litellm._async_failure_callback = [litellm._async_failure_callback] if litellm._async_failure_callback else []
    if _auto_tune_dep_failure not in litellm._async_failure_callback:
        litellm._async_failure_callback.append(_auto_tune_dep_failure)
        print(f"[AUTO-TUNE-DEP] registered (total async_failure={len(litellm._async_failure_callback)})")


# 回调在 _get_litellm_router() 内部 Router 创建后注册（避免被 Router.__init__ 覆盖）


# ── 全局异常处理器 ──
# ── 上游模型 temperature 约束修复 ──
# moonshot/kimi-k3 只接受 temperature=1。若客户端透传了其他温度值，
# litellm 会把请求发到上游后收到 BadRequestError: field Temperature invalid。
# 这里按 litellm_model 前缀强制规范化，避免把非法参数送给不支持的上游。
_TEMP_CONSTRAINT_PREFIXES = {
    "moonshot/": 1.0,
}

def _force_supported_temperature(kwargs: dict, litellm_model: str, providers: list = None) -> None:
    """对已知存在 temperature 限制的上游模型强制设置合法值。
    调用方必须在把 kwargs 发给 litellm/router 之前调用此函数。

    litellm_model 可以是客户端模型名（如 'sensenova-glm-5.2-133'）或上游 litellm_model（如 'moonshot/kimi-k3'）。
    若传入 providers，则同时匹配 provider.litellm_model，覆盖客户端名不匹配前缀的场景。"""
    lm = (litellm_model or "").lower()
    for prefix, forced in _TEMP_CONSTRAINT_PREFIXES.items():
        if lm.startswith(prefix):
            if "temperature" in kwargs and kwargs["temperature"] != forced:
                print(f"[TEMP-FIX] forcing temperature={forced} for {litellm_model}")
            kwargs["temperature"] = forced
            return
    if providers:
        for p in providers:
            plm = (p.get("litellm_model") or "").lower()
            for prefix, forced in _TEMP_CONSTRAINT_PREFIXES.items():
                if plm.startswith(prefix):
                    if "temperature" in kwargs and kwargs["temperature"] != forced:
                        print(f"[TEMP-FIX] forcing temperature={forced} for provider={p.get('model_name')} (litellm_model={plm})")
                    kwargs["temperature"] = forced
                    break


def _infer_error_code(exc: Exception) -> str:
    """从异常中推断 HTTP 错误码"""
    msg = str(exc).lower()
    if '429' in msg or 'rate limit' in msg or 'ratelimit' in msg:
        return '429'
    if 'timeout' in msg or 'timed out' in msg or 'time_out' in msg:
        return '408'
    if '401' in msg or 'unauthorized' in msg or 'invalid api key' in msg:
        return '401'
    if '403' in msg or 'forbidden' in msg or 'quota' in msg:
        return '403'
    if '500' in msg or 'internal server error' in msg:
        return '500'
    if '502' in msg or 'bad gateway' in msg:
        return '502'
    if '503' in msg or 'service unavailable' in msg:
        return '503'
    if 'rpm' in msg or 'requests per minute' in msg:
        return '429'
    if 'tpm' in msg or 'tokens per minute' in msg:
        return '429'
    if 'disabled' in msg or 'insufficient' in msg or 'exceeded' in msg:
        return '403'
    return '500'


def _infer_error_status(exc: Exception) -> str:
    """从异常中推断上游状态"""
    msg = str(exc).lower()
    code = _infer_error_code(exc)
    if code == '429':
        if 'rpm' in msg or 'request' in msg:
            return 'rpm_busy'
        if 'tpm' in msg or 'token' in msg:
            return 'tpm_exceeded'
        return 'rpm_busy'
    if code in ('401', '403'):
        return 'invalid'
    if code == '408':
        return 'timeout'
    if code in ('500', '502', '503'):
        return 'error'
    return 'error'


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    print(f"[ERROR] {request.method} {request.url.path}: {exc}")
    print(tb)
    return JSONResponse(status_code=500, content={"detail": str(exc)[:500]})

# ── 静态文件 ──
STATIC_DIR = ROOT / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ── Jinja2 模板引擎（手动构建，避免 Starlette/Jinja2 3.1.6 兼容问题） ──
TEMPLATES_DIR = ROOT / "templates"
TEMPLATES_DIR.mkdir(exist_ok=True)
_jinja_env = jinja2.Environment(
    loader=jinja2.FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=True,
    enable_async=False,
)
_jinja_env.filters["timestamp_to_str"] = lambda ts: datetime.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S") if ts else "-"
_jinja_env.filters["tojson"] = lambda obj: json.dumps(obj, ensure_ascii=False)
_jinja_env.filters["num_fmt"] = lambda n: "{:,}".format(int(n)) if n is not None else "-"

def _ts_to_relative(ts):
    if not ts:
        return "-"
    now = time.time()
    delta = now - ts
    if delta < 0:
        return "刚刚"
    if delta < 60:
        return f"{int(delta)}秒前"
    if delta < 3600:
        return f"{int(delta // 60)}分钟前"
    if delta < 86400:
        return f"{int(delta // 3600)}小时前"
    return datetime.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")
_jinja_env.filters["ts_to_rel"] = _ts_to_relative

def _render(template_name: str, context: dict) -> str:
    return _jinja_env.get_template(template_name).render(context)

# ── 全局锁 ──
_rate_limit_lock = threading.Lock()
_rate_limit_tracker: dict[str, dict] = {}  # api_key_id -> {rpm_count, window_start}


# ═══════════════════════════════════════════════
#  Rate Limiter
# ═══════════════════════════════════════════════

def check_rate_limit(api_key_rec: dict) -> bool:
    """返回 True 表示通过限流检查"""
    rpm = api_key_rec.get("rpm_limit", 0)
    if rpm <= 0:
        return True
    key_id = api_key_rec["key_id"]
    now = time.time()
    window = 60.0

    with _rate_limit_lock:
        cur = _rate_limit_tracker.get(key_id)
        if not cur or now - cur["start"] > window:
            _rate_limit_tracker[key_id] = {"start": now, "count": 1}
            return True
        if cur["count"] >= rpm:
            return False
        cur["count"] += 1
        return True


# ═══════════════════════════════════════════════
#  OpenAI-Compatible Proxy
# ═══════════════════════════════════════════════

def _describe_fallback_chain(fb_graph: dict, vm_counts: dict) -> str:
    """生成可读的 fallback 链描述，如 glm-5.2(3)->deepseek-v4-flash(3)->lite(3)"""
    if not fb_graph:
        return "无 fallback 链"
    lines = []
    for start, targets in fb_graph.items():
        cnt = vm_counts.get(start, 0)
        fb_parts = [f"{t}({vm_counts.get(t, 0)})" for t in targets]
        joined = "->".join(fb_parts)
        lines.append(f"{start}({cnt})->{joined}")
    return " | ".join(lines) if lines else "无 fallback 链"


def _build_litellm_config() -> dict:
    """从数据库构建 litellm proxy 配置"""
    providers = list_providers()
    if not providers:
        return {"model_list": [], "router_settings": {}, "litellm_settings": {}}

    model_list = []
    for p in providers:
        if not p["enabled"]:
            continue
        entry = {
            "model_name": p["model_name"],
            "model_info": {
                "id": p["id"],
                "provider_id": p["id"],
            },
            "litellm_params": {
                "model": p["litellm_model"],
            }
        }
        if p["api_base"]:
            entry["litellm_params"]["api_base"] = p["api_base"]
        if p["api_key"]:
            entry["litellm_params"]["api_key"] = p["api_key"]
        # 不传 rpm/tpm — 虚拟模型成员路由不做任何限速控制
        # 只看：enabled=0（永久禁用）或 429 暂停（临时禁用 3 分钟）
        # NOTE: 不再设置 litellm_params["stream"]——它会导致 litellm Router 在
        # stream=True 请求中排除该 deployment，造成路由不均衡。stream 模式由请求侧决定。
        if p["extra_params"] and p["extra_params"] != "{}":
            extra = json.loads(p["extra_params"])
            entry["litellm_params"].update(extra)
        # 上游超时控制：hang 时自动 fallback（从 providers.timeout 读取，0=不限制）
        t = p.get("timeout")
        if t and t > 0:
            entry["litellm_params"]["timeout"] = t
        model_list.append(entry)

    # 虚拟模型：把成员以虚拟名为 model_name 加入 model_list，litellm Router 自动负载均衡
    for vm in list_virtual_models():
        if not vm["enabled"]:
            continue
        for m in vm.get("members", []):
            if not m.get("enabled", 1) or not m.get("provider_enabled", 1):
                continue
            # Skip paused members (429 rate limit)
            if is_member_paused(vm["id"], m["provider_id"]):
                print(f"[VM-PAUSE] Skipping paused member: vid={vm['id']} pid={m['provider_id']}")
                continue
            # 找到对应 provider 的完整配置
            p = None
            for pp in providers:
                if pp["id"] == m["provider_id"] and pp["enabled"]:
                    p = pp
                    break
            if not p:
                continue
            entry = {
                "model_name": vm["name"],  # 虚拟名作为客户端模型名
                "model_info": {
                    "id": p["id"] * 10000 + vm["id"],  # 唯一 ID 避免冲突
                    "provider_id": p["id"],
                    "virtual_id": vm["id"],
                },
                "litellm_params": {
                    "model": p["litellm_model"],
                }
            }
            if p["api_base"]:
                entry["litellm_params"]["api_base"] = p["api_base"]
            if p["api_key"]:
                entry["litellm_params"]["api_key"] = p["api_key"]
            # 不传 rpm/tpm — 虚拟模型成员只看 enabled 和 429 暂停状态
            # NOTE: 同上，不设置 litellm_params["stream"]，避免 Router 排除该 deployment
            if p["extra_params"] and p["extra_params"] != "{}":
                extra = json.loads(p["extra_params"])
                entry["litellm_params"].update(extra)
            t = p.get("timeout")
            if t and t > 0:
                entry["litellm_params"]["timeout"] = t
            model_list.append(entry)

    # Build fallbacks (只用 enabled=1 的规则构建 litellm Router)
    fallbacks_raw = list_enabled_fallbacks()
    fb_map = {}
    for f in fallbacks_raw:
        fb_map.setdefault(f["primary_model"], []).append(f["fallback_model"])

    # 动态计算 num_retries = 最长 fallback 链的成员总数
    # num_retries 是整个请求的总重试次数，按最长链计算确保每个虚拟模型都能试完成员
    # 构建 fallback 图
    fb_graph = {}
    for f in fallbacks_raw:
        fb_graph.setdefault(f["primary_model"], []).append(f["fallback_model"])
    # 每个虚拟模型的启用成员数
    vm_counts = {}
    for vm in list_virtual_models():
        if vm["enabled"]:
            vm_counts[vm["name"]] = sum(
                1 for m in vm.get("members", [])
                if m.get("enabled", 1) and m.get("provider_enabled", 1)
            )
    # DFS 找最长链（每个虚拟模型都可能被直接请求，取最大）
    def longest_chain(start, seen=None):
        if seen is None:
            seen = set()
        if start in seen:
            return 0
        seen.add(start)
        own = vm_counts.get(start, 0)
        best = 0
        for fb in fb_graph.get(start, []):
            child = longest_chain(fb, seen.copy())
            if child > best:
                best = child
        return own + best
    max_chain = 0
    for name in vm_counts:
        c = longest_chain(name)
        if c > max_chain:
            max_chain = c
    max_members = max(2, max_chain)

    # 存储到全局变量，供仪表盘显示
    global _router_chain_info
    _router_chain_info = {
        "max_chain": max_chain,
        "num_retries": max_members,
        "chain_detail": _describe_fallback_chain(fb_graph, vm_counts),
    }

    # Router kwargs are flat (not nested)
    kwargs = {
        "model_list": model_list,
        # allowed_fails 调高，避免 litellm Router 在少数失败后把成员长期排除，
        # 让虚拟模型的暂停/恢复机制成为唯一的临时禁用手段。
        "allowed_fails": 999999,
        "cooldown_time": 10,
        "routing_strategy": "simple-shuffle",
        "optional_pre_call_checks": [],
        "num_retries": max(2, max_members),  # 至少 2 次重试，确保成员间 failover
    }
    if fb_map:
        kwargs["fallbacks"] = [{k: v} for k, v in fb_map.items()]

    return kwargs


# ── 全局 Router 单例 ──
_litellm_router: Optional[litellm.Router] = None
_router_chain_info: dict = {"max_chain": 0, "num_retries": 0, "chain_detail": ""}


# ── Router pause expiry tracking ──
_router_created_at: float = 0


def _invalidate_router_if_pauses_expired():
    """Check if any pauses expired since last Router creation, rebuild if so."""
    global _litellm_router, _router_created_at
    if _litellm_router is None or _router_created_at == 0:
        return
    try:
        if any_pauses_expired(_router_created_at):
            print("[VM-PAUSE] Router rebuilt: pause expired")
            _litellm_router = None
            _router_created_at = time.time()
    except Exception:
        pass

def _get_litellm_router():
    """延迟创建 litellm Router（进程内单例，避免每次请求重建）"""
    global _litellm_router
    if _litellm_router is not None:
        _invalidate_router_if_pauses_expired()
        if _litellm_router is not None:
            return _litellm_router
    from litellm import Router
    kwargs = _build_litellm_config()
    if not kwargs["model_list"]:
        raise HTTPException(status_code=503, detail="No upstream providers configured")
    _fix_litellm_loggers()
    _litellm_router = Router(**kwargs)
    _fix_litellm_loggers()
    _register_dep_failure_callback()
    # 幂等注册：检查是否已有 AutoTuneCallback 实例
    existing = [cb for cb in (litellm._async_success_callback + litellm._async_failure_callback)
                 if isinstance(cb, AutoTuneCallback)]
    if not existing:
        _auto_cb = AutoTuneCallback()
        # ★ 必须用 _async_ 版本，显式注册到 litellm._async_success_callback/_async_failure_callback
        #   litellm Router 内部调用的是 _async_success_callback，不是 success_callback
        # 直接 append 到 _async_success_callback，绕过 logging_callback_manager 的
        # _is_async_callable 检测（它检测的是 callable 类型而非方法是否存在 async 版本）
        litellm._async_success_callback.append(_auto_cb)
        litellm._async_failure_callback.append(_auto_cb)
        print(f"[AUTO-TUNE-CB] registered: async_success={len(litellm._async_success_callback)} async_failure={len(litellm._async_failure_callback)}")
    else:
        print(f"[AUTO-TUNE-CB] already registered, skip")
    return _litellm_router


def _fix_litellm_loggers():
    """修复 litellm 库把 propagate 改回 True 导致的日志双份"""
    lite_fmt = "%(asctime)s - %(name)s:%(levelname)s: %(filename)s:%(lineno)d - %(message)s"
    uv_fmt = "%(levelname)s: %(message)s"
    for name, fmt, level in [
        ("LiteLLM",          lite_fmt, logging.INFO),
        ("LiteLLM Proxy",    lite_fmt, logging.INFO),
        ("LiteLLM Router",   lite_fmt, logging.INFO),
        ("litellm",          lite_fmt, logging.INFO),
        ("uvicorn",          uv_fmt,   logging.INFO),
        ("uvicorn.error",    uv_fmt,   logging.INFO),
        ("uvicorn.access",   uv_fmt,   logging.INFO),
    ]:
        lg = logging.getLogger(name)
        lg.handlers.clear()
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S" if fmt == lite_fmt else None))
        lg.addHandler(h)
        lg.setLevel(level)
        lg.propagate = False


class ChatRequest(BaseModel):
    model: str
    messages: list
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    stop: Optional[list[str] | str] = None
    tools: Optional[list] = None
    tool_choice: Optional[dict | str] = None
    response_format: Optional[dict] = None
    n: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[dict] = None
    user: Optional[str] = None


async def _auth_dependency(request: Request) -> dict:
    """验证请求 API Key，返回 key 记录"""
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
    api_key = auth[7:]
    rec = validate_api_key(api_key)
    if not rec:
        raise HTTPException(status_code=401, detail="Invalid or disabled API key")
    if not check_rate_limit(rec):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    return rec


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(body: ChatRequest, request: Request):
    key_rec = await _auth_dependency(request)
    print(f"[REQ] key={key_rec.get('name') or key_rec['key_id'][:8]}  model={body.model}")

    # 检查模型权限
    allowed_models = json.loads(key_rec["models"] or "[]")
    if allowed_models and body.model not in allowed_models:
        raise HTTPException(
            status_code=403,
            detail=f"Model '{body.model}' not allowed for this API key"
        )

    # 获取上游 provider_id
    provider_id = None
    providers = list_providers()
    for p in providers:
        if p["model_name"] == body.model:
            provider_id = p["id"]
            break
    if provider_id is None:
        # 找 litellm_model 匹配
        for p in providers:
            if p["litellm_model"] == body.model:
                provider_id = p["id"]
                break

    try:
        t0 = time.perf_counter()

        # ★ sequential_429_rotate 虚拟模型：绕过 Router 随机 shuffle，按 sort_order 顺序尝试
        _vm_check = get_virtual_model(body.model)
        if _vm_check and _vm_check.get("enabled") and _vm_check.get("strategy") == "sequential_429_rotate":
            if body.stream:
                return await _sequential_stream_completion(body, key_rec, t0)
            else:
                return await _sequential_chat_completion(body, key_rec, t0)

        router = _get_litellm_router()

        # 获取该模型的 request_timeout（从 providers.timeout 读取，0=不限制）
        req_timeout = None
        for p in providers:
            if p.get("model_name") == body.model:
                t = p.get("timeout")
                if t and int(t) > 0:
                    req_timeout = int(t)
                break

        kwargs = {
            "model": body.model,
            "messages": [m.model_dump() if hasattr(m, 'model_dump') else m for m in body.messages],
            "stream": body.stream,
        }
        if req_timeout:
            kwargs["request_timeout"] = req_timeout
        if body.temperature is not None:
            kwargs["temperature"] = body.temperature
        if body.top_p is not None:
            kwargs["top_p"] = body.top_p
        if body.max_tokens is not None:
            kwargs["max_tokens"] = body.max_tokens
        if body.stop is not None:
            kwargs["stop"] = body.stop
        # ★ 关键修复：透传 tools / tool_choice / response_format 等参数
        # 4004 自定义代理之前丢掉了这些参数，导致模型收不到工具定义，
        # 进而输出畸形文本（如 raw tool-use 标签）而非结构化 tool_calls
        if body.tools is not None:
            kwargs["tools"] = body.tools
        if body.tool_choice is not None:
            kwargs["tool_choice"] = body.tool_choice
        if body.response_format is not None:
            kwargs["response_format"] = body.response_format
        if body.n is not None:
            kwargs["n"] = body.n
        if body.presence_penalty is not None:
            kwargs["presence_penalty"] = body.presence_penalty
        if body.frequency_penalty is not None:
            kwargs["frequency_penalty"] = body.frequency_penalty
        if body.logit_bias is not None:
            kwargs["logit_bias"] = body.logit_bias
        if body.user is not None:
            kwargs["user"] = body.user

        _force_supported_temperature(kwargs, body.model, providers)
        if body.stream:
            return await _stream_response(router, kwargs, key_rec, t0, provider_id)
        else:
            return await _non_stream_response(router, kwargs, key_rec, t0, provider_id)

    except HTTPException:
        raise
    except Exception as e:
        err_msg = f"{type(e).__name__}: {str(e)}"
        # 推断错误码和状态
        error_code = _infer_error_code(e)
        error_status = _infer_error_status(e)
        # upstream_status 调用计数由 AutoTuneCallback 统一更新（回调能拿到真实 pid）
        add_log({
            "ts": time.time(),
            "api_key_id": key_rec["key_id"],
            "model": body.model,
            "status": "error",
            "error": err_msg[:500],
            "routing": json.dumps({"response_model": body.model}),
        })
        # 429 -> 429, 其他 -> 502
        http_code = 429 if error_code == '429' else 502
        raise HTTPException(status_code=http_code, detail=err_msg)


def _build_sequential_chain(vm):
    """按 sort_order 构建 sequential_429_rotate 虚拟模型的可用成员链（跳过 paused/禁用）。"""
    providers = list_providers()
    prov_by_id = {p["id"]: p for p in providers}
    active_members = []
    for m in vm.get("members", []):
        if not m.get("enabled", 1) or not m.get("provider_enabled", 1):
            continue
        if is_member_paused(vm["id"], m["provider_id"]):
            print(f"[VM-PAUSE] Skipping paused member: vid={vm['id']} pid={m['provider_id']}")
            continue
        p = prov_by_id.get(m["provider_id"])
        if p and p["enabled"]:
            active_members.append((m, p))
    return active_members


def _extract_routing_info_from_resp(response):
    """从 litellm 响应提取 response_model，供 fallback 统计。"""
    try:
        if isinstance(response, dict):
            return response.get("model", "")
        if hasattr(response, "model_dump"):
            return response.model_dump().get("model", "")
        return getattr(response, "model", "") or ""
    except Exception:
        return ""


async def _sequential_chat_completion(body, key_rec, t0):
    """sequential_429_rotate 虚拟模型专用路径：绕过 Router 随机选择，
    按 sort_order 顺序逐个直连尝试成员，429/500 时把该成员移至末尾并继续下一个。
    全部失败时：全部 429 -> 429；含其他错误 -> 502。"""
    model = body.model
    vm = get_virtual_model(model)
    active_members = _build_sequential_chain(vm)
    if not active_members:
        raise HTTPException(status_code=404, detail=f"Virtual model '{model}' has no enabled members")

    # 透传 body 参数（同 chat_completions 主路径）
    base_kwargs = {
        "messages": [m.model_dump() if hasattr(m, "model_dump") else m for m in body.messages],
    }
    if body.temperature is not None:
        base_kwargs["temperature"] = body.temperature
    if body.top_p is not None:
        base_kwargs["top_p"] = body.top_p
    if body.max_tokens is not None:
        base_kwargs["max_tokens"] = body.max_tokens
    if body.stop is not None:
        base_kwargs["stop"] = body.stop
    if body.tools is not None:
        base_kwargs["tools"] = body.tools
    if body.tool_choice is not None:
        base_kwargs["tool_choice"] = body.tool_choice
    if body.response_format is not None:
        base_kwargs["response_format"] = body.response_format
    if body.n is not None:
        base_kwargs["n"] = body.n
    if body.presence_penalty is not None:
        base_kwargs["presence_penalty"] = body.presence_penalty
    if body.frequency_penalty is not None:
        base_kwargs["frequency_penalty"] = body.frequency_penalty
    if body.logit_bias is not None:
        base_kwargs["logit_bias"] = body.logit_bias
    if body.user is not None:
        base_kwargs["user"] = body.user

    print(f"[SEQ] model={model} chain={[p['model_name'] for _, p in active_members]}")

    last_exc = None
    last_code = None
    all_429 = True

    for m, p in active_members:
        pid = p["id"]
        req_timeout = int(p.get("timeout") or 0) or None
        kwargs = {"model": p["litellm_model"], **base_kwargs}
        if req_timeout:
            kwargs["request_timeout"] = req_timeout
        # Pass explicit api_key + api_base so litellm routes to the correct provider
        if p.get("api_key"):
            kwargs["api_key"] = p["api_key"]
        if p.get("api_base"):
            kwargs["api_base"] = p["api_base"]

        try:
            _force_supported_temperature(kwargs, p["litellm_model"])
            response = await litellm.acompletion(**kwargs)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            update_upstream_status(pid, "ok", "", "", latency_ms)
            record_success(pid)
            # 状态灯事件：sequential 直连路径绕过 AutoTuneCallback，需手动记录
            _record_virtual_member_event(vm["id"], pid, "success")
            _record_success_event(p["model_name"])
            print(f"[SEQ-OK] {p['model_name']} {latency_ms}ms in=0 out=0")

            # 非流式：直接构建 JSONResponse 返回，并把 model 换成虚拟名
            if isinstance(response, dict):
                resp_dict = response
            elif hasattr(response, "model_dump"):
                resp_dict = response.model_dump(exclude_none=True)
            else:
                resp_dict = response.dict(exclude_none=True)
            resp_dict["model"] = model

            in_tok = (resp_dict.get("usage") or {}).get("prompt_tokens") or 0
            out_tok = (resp_dict.get("usage") or {}).get("completion_tokens") or 0
            if out_tok == 0:
                try:
                    ch = resp_dict.get("choices") or []
                    if ch:
                        msg = ch[0].get("message") or ch[0].get("delta") or {}
                        text = msg.get("content") or ""
                        if text:
                            out_tok = len(text.encode("utf-8"))
                except Exception:
                    pass
            # 推理模型（reasoning）content 可能为 None，尝试 reasoning_content
            if out_tok == 0:
                try:
                    ch = resp_dict.get("choices") or []
                    if ch:
                        psf = ch[0].get("provider_specific_fields") or {}
                        rc = psf.get("reasoning_content") or ""
                        if not rc and hasattr(response, 'choices') and response.choices:
                            rc = getattr(getattr(response.choices[0], 'message', None), 'reasoning_content', None) or ""
                        if rc:
                            out_tok = len(rc.encode("utf-8"))
                except Exception:
                    pass
            if in_tok == 0:
                in_tok = len(str(kwargs.get("messages") or []).encode("utf-8"))

            add_log({
                "ts": time.time(),
                "api_key_id": key_rec["key_id"],
                "model": model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": latency_ms,
                "status": "ok",
                "routing": json.dumps({"response_model": _extract_routing_info_from_resp(response)}, ensure_ascii=False),
            })
            return JSONResponse(content=resp_dict)

        except Exception as e:
            err_msg = str(e)
            code = _infer_error_code(e)
            status = _infer_error_status(e)
            last_exc = e
            last_code = code
            update_upstream_status(pid, status, err_msg[:500], code, 0)
            record_failure(pid, "tpm" if "token" in err_msg.lower() else "rpm", err_msg[:500])
            # 状态灯事件：sequential 直连路径绕过 AutoTuneCallback，需手动记录
            _record_virtual_member_event(vm["id"], pid, "failure")
            # 429/500 时移到末尾 + 暂停，继续下一个
            if code in ("429", "500"):
                is_429 = (code == "429")
                if is_429:
                    all_429 = True
                else:
                    all_429 = False
                try:
                    cnt = pause_virtual_member(vm["id"], pid, 180)
                    print(f"[VM-PAUSE] vid={vm['id']} pid={pid} {code}#{cnt} paused 180s")
                except Exception as ex:
                    print(f"[VM-PAUSE] ERROR: {ex}")
                try:
                    rotate_virtual_member_to_end(vm["id"], pid)
                    print(f"[ROTATE] vid={vm['id']} pid={pid} -> moved to end (sequential_429_rotate)")
                except Exception as ex:
                    print(f"[ROTATE] ERROR: {ex}")
                print(f"[SEQ-FB] {p['model_name']} {code}, trying next...")
                continue
            else:
                # 非 429/500（如 401/403/503）直接透传
                all_429 = False
                http_code = int(code) if code.isdigit() else 502
                if http_code < 400 or http_code > 599:
                    http_code = 502
                raise HTTPException(status_code=http_code, detail=err_msg[:500])

    # 全部失败
    err_msg = str(last_exc) if last_exc else "all upstream failed"
    if all_429:
        raise HTTPException(status_code=429, detail=err_msg[:500])
    raise HTTPException(status_code=502, detail=err_msg[:500])


async def _non_stream_response(router, kwargs, key_rec, t0, provider_id=None):
    response = await router.acompletion(**kwargs)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    # 提取路由信息（litellm 库原生日志已覆盖路由/fallback/200 OK，无需重复打印）
    routing_info = _extract_routing(response, kwargs.get('model', ''))

    usage = response.get("usage", {}) if isinstance(response, dict) else getattr(response, "usage", None)
    input_tokens = 0
    output_tokens = 0
    if usage:
        if isinstance(usage, dict):
            input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
            output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
            if output_tokens == 0:
                total = usage.get("total_tokens") or usage.get("total") or 0
                if total > input_tokens:
                    output_tokens = total - input_tokens
        else:
            input_tokens = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", None) or 0
            output_tokens = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", None) or 0
            if output_tokens == 0:
                total = getattr(usage, "total_tokens", None) or getattr(usage, "total", None) or 0
                if total > input_tokens:
                    output_tokens = total - input_tokens
    # Fallback: extract content from response
    if output_tokens == 0:
        try:
            if isinstance(response, dict):
                rd = response
            else:
                rd = response.model_dump()
            choices = rd.get("choices", [])
            if choices:
                msg = choices[0].get("message", {}) or choices[0].get("delta", {})
                text = msg.get("content", "") or ""
                if text:
                    output_tokens = len(text.encode("utf-8"))
        except Exception:
            pass
    if input_tokens == 0:
        msgs = kwargs.get("messages", [])
        if msgs:
            input_tokens = len(str(msgs).encode("utf-8"))

    # upstream_status 调用计数由 AutoTuneCallback 统一更新（回调能拿到真实 pid，此处 provider_id 可能为 None）

    add_log({
        "ts": time.time(),
        "api_key_id": key_rec["key_id"],
        "model": kwargs["model"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "status": "ok",
        "routing": json.dumps(routing_info, ensure_ascii=False) if routing_info else "",
    })

    # ★ 对齐 4000：序列化时 exclude_none=True
    # 4000 官方输出无 system_fingerprint / tool_calls:null / function_call:null；exclude_none 恰好去掉这些
    if isinstance(response, dict):
        resp_dict = response
    elif hasattr(response, "model_dump"):
        resp_dict = response.model_dump(exclude_none=True)
    else:
        resp_dict = response.dict(exclude_none=True)
    return resp_dict


async def _stream_response(router, kwargs, key_rec, t0, provider_id=None):
    """★ 对齐 4000：直接透传 litellm 原生 SSE chunk，不做 model_dump / 序列化"""
    from fastapi.responses import StreamingResponse
    import json as _json

    async def _flatten_iter(stream):
        """递归展开 FallbackStreamWrapper 等嵌套 async iterable，保证健壮性"""
        async for item in stream:
            if hasattr(item, '__aiter__'):
                async for sub in _flatten_iter(item):
                    yield sub
            else:
                yield item

    def _ser_chunk(chunk):
        """序列化单个 chunk，exclude_none=True 对齐 4000"""
        if hasattr(chunk, 'model_dump'):
            d = chunk.model_dump(exclude_none=True)
        elif hasattr(chunk, 'dict'):
            d = chunk.dict(exclude_none=True)
        elif isinstance(chunk, dict):
            d = {k: v for k, v in chunk.items() if v is not None}
        else:
            d = {"error": str(chunk)}
        d.pop("_hidden_params", None)
        return d

    async def generate():
        full_text = ""
        input_tokens = kwargs.get("max_tokens", 0)
        output_tokens = 0
        routing_info = {}
        try:
            stream_result = router.acompletion(**kwargs)
            # litellm Router.acompletion(stream=True) 返回 coroutine，先 await 得到 async generator
            if hasattr(stream_result, '__aiter__'):
                stream_obj = stream_result
            else:
                stream_obj = await stream_result
            async for chunk in _flatten_iter(stream_obj):
                chunk_dict = _ser_chunk(chunk)
                # ★ 对齐 4000：litellm chunk 的 model 是内部名（如 glm-5.2），
                # 官方 proxy 会替换为请求的 model_name，这里同样处理
                if not routing_info and chunk_dict.get("model"):
                    routing_info = {"response_model": chunk_dict["model"]}
                chunk_dict["model"] = kwargs.get("model", chunk_dict.get("model", ""))
                yield f"data: {_json.dumps(chunk_dict, ensure_ascii=False)}\n\n"

                # 统计 token
                try:
                    choices = chunk_dict.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "") or ""
                        full_text += content
                except Exception:
                    pass

            output_tokens = max(1, len(full_text) // 2)
            if provider_id:
                update_upstream_status(provider_id, 'ok', '', '', int((time.perf_counter() - t0) * 1000))
                # 成功计数由 AutoTuneCallback 统一处理
            yield "data: [DONE]\n\n"
        except Exception as e:
            error_code = _infer_error_code(e)
            error_status = _infer_error_status(e)
            if provider_id:
                update_upstream_status(provider_id, error_status, str(e)[:500], error_code)
                # 失败计数由 AutoTuneCallback 统一处理
            yield f"data: {_json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
        finally:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if output_tokens == 0 and full_text:
                output_tokens = len(full_text.encode("utf-8"))
            if input_tokens == 0:
                msgs = kwargs.get("messages", [])
                if msgs:
                    input_tokens = len(str(msgs).encode("utf-8"))
            add_log({
                "ts": time.time(),
                "api_key_id": key_rec["key_id"],
                "model": kwargs["model"],
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
                "status": "ok",
                "routing": _json.dumps(routing_info, ensure_ascii=False) if routing_info else "",
            })

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


async def _sequential_stream_completion(body, key_rec, t0):
    """sequential_429_rotate 虚拟模型流式路径：按 sort_order 顺序直连，429/500 移到末尾。"""
    from fastapi.responses import StreamingResponse
    import json as _json
    model = body.model
    vm = get_virtual_model(model)
    active_members = _build_sequential_chain(vm)
    if not active_members:
        raise HTTPException(status_code=404, detail=f"Virtual model '{model}' has no enabled members")

    base_kwargs = {
        "messages": [m.model_dump() if hasattr(m, "model_dump") else m for m in body.messages],
    }
    if body.temperature is not None:
        base_kwargs["temperature"] = body.temperature
    if body.top_p is not None:
        base_kwargs["top_p"] = body.top_p
    if body.max_tokens is not None:
        base_kwargs["max_tokens"] = body.max_tokens
    if body.stop is not None:
        base_kwargs["stop"] = body.stop
    if body.tools is not None:
        base_kwargs["tools"] = body.tools
    if body.tool_choice is not None:
        base_kwargs["tool_choice"] = body.tool_choice
    if body.response_format is not None:
        base_kwargs["response_format"] = body.response_format
    if body.n is not None:
        base_kwargs["n"] = body.n

    print(f"[SEQ] model={model} stream=True chain={[p['model_name'] for _, p in active_members]}")

    def _ser_chunk(chunk):
        if hasattr(chunk, 'model_dump'):
            d = chunk.model_dump(exclude_none=True)
        elif hasattr(chunk, 'dict'):
            d = chunk.dict(exclude_none=True)
        elif isinstance(chunk, dict):
            d = {k: v for k, v in chunk.items() if v is not None}
        else:
            d = {"error": str(chunk)}
        d.pop("_hidden_params", None)
        return d

    async def _flatten_iter(stream):
        async for item in stream:
            if hasattr(item, '__aiter__'):
                async for sub in _flatten_iter(item):
                    yield sub
            else:
                yield item

    async def generate():
        full_text = ""
        last_exc = None
        all_429 = True
        for m, p in active_members:
            pid = p["id"]
            req_timeout = int(p.get("timeout") or 0) or None
            kwargs = {"model": p["litellm_model"], **base_kwargs, "stream": True}
            if req_timeout:
                kwargs["request_timeout"] = req_timeout
            # Pass explicit api_key + api_base so litellm routes to the correct provider
            if p.get("api_key"):
                kwargs["api_key"] = p["api_key"]
            if p.get("api_base"):
                kwargs["api_base"] = p["api_base"]
            try:
                _force_supported_temperature(kwargs, p["litellm_model"])
                stream_result = litellm.acompletion(**kwargs)
                if hasattr(stream_result, '__aiter__'):
                    stream_obj = stream_result
                else:
                    stream_obj = await stream_result
                latency_ms = int((time.perf_counter() - t0) * 1000)
                update_upstream_status(pid, "ok", "", "", latency_ms)
                # 状态灯事件：sequential 直连路径绕过 AutoTuneCallback，需手动记录
                _record_virtual_member_event(vm["id"], pid, "success")
                _record_success_event(p["model_name"])
                print(f"[SEQ-OK] {p['model_name']} stream start")
                async for chunk in _flatten_iter(stream_obj):
                    chunk_dict = _ser_chunk(chunk)
                    chunk_dict["model"] = model
                    yield f"data: {_json.dumps(chunk_dict, ensure_ascii=False)}\n\n"
                    try:
                        ch = chunk_dict.get("choices") or []
                        if ch:
                            delta = ch[0].get("delta") or {}
                            full_text += delta.get("content") or ""
                    except Exception:
                        pass
                yield "data: [DONE]\n\n"
                add_log({
                    "ts": time.time(),
                    "api_key_id": key_rec["key_id"],
                    "model": model,
                    "input_tokens": 0,
                    "output_tokens": max(1, len(full_text) // 2),
                    "latency_ms": latency_ms,
                    "status": "ok",
                    "routing": "",
                })
                return
            except Exception as e:
                last_exc = e
                code = _infer_error_code(e)
                if code in ("429", "500"):
                    update_upstream_status(pid, _infer_error_status(e), str(e)[:500], code, 0)
                    _record_virtual_member_event(vm["id"], pid, "failure")
                    try:
                        cnt = pause_virtual_member(vm["id"], pid, 180)
                        print(f"[VM-PAUSE] vid={vm['id']} pid={pid} {code}#{cnt} paused 180s")
                    except Exception as ex:
                        print(f"[VM-PAUSE] ERROR: {ex}")
                    try:
                        rotate_virtual_member_to_end(vm["id"], pid)
                        print(f"[ROTATE] vid={vm['id']} pid={pid} -> moved to end")
                    except Exception as ex:
                        print(f"[ROTATE] ERROR: {ex}")
                    print(f"[SEQ-FB] {p['model_name']} {code}, trying next...")
                    continue
                else:
                    all_429 = False
                    break
        # 全部失败
        err_msg = str(last_exc) if last_exc else "all upstream failed"
        http_code = 429 if (all_429 and last_exc) else 502
        yield f"data: {_json.dumps({'error': err_msg[:500]}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


def _build_model_list(mode: str = "") -> list:
    """构建 /v1/models 列表。
    mode='all' 或空 → 返回全部模型（普通 + 虚拟）
    mode='virtual' → 只返回虚拟模型
    """
    if not mode:
        mode = get_setting("model_list_mode", "all")
    providers = list_providers()
    seen = set()
    models = []
    if mode == "all":
        for p in providers:
            if p["enabled"]:
                models.append({
                    "id": p["model_name"],
                    "object": "model",
                    "created": int(p["created_at"]),
                    "owned_by": "gateway",
                })
                seen.add(p["model_name"])
    # 虚拟模型
    for vm in list_virtual_models():
        if vm["enabled"] and vm["name"] not in seen:
            models.append({
                "id": vm["name"],
                "object": "model",
                "created": int(time.time()),
                "owned_by": "virtual",
            })
            seen.add(vm["name"])
    if mode == "virtual":
        models = [m for m in models if m["owned_by"] == "virtual"]
    return models


@app.get("/v1/models")
@app.get("/models")
async def list_models(request: Request):
    """免鉴权的模型列表，/v1/models 和 /models 均不需要鉴权。"""
    # 支持 ?mode=all|virtual 查询参数，优先级高于配置项
    mode = request.query_params.get("mode", "")
    return {"object": "list", "data": _build_model_list(mode)}


# ── Model List Mode 切换（仪表盘用） ──

@app.get("/admin/api/model-list-mode")
async def api_get_model_list_mode(request: Request):
    """获取当前模型列表模式"""
    _require_admin(request)
    mode = get_setting("model_list_mode", "all")
    return JSONResponse({"mode": mode})


@app.post("/admin/api/model-list-mode")
async def api_set_model_list_mode(request: Request):
    """切换模型列表模式: all=全部模型, virtual=只返回虚拟模型"""
    _require_admin(request)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Expect JSON body with 'mode' field")
    mode = body.get("mode", "")
    if mode not in ("all", "virtual"):
        raise HTTPException(400, "mode must be 'all' or 'virtual'")
    set_setting("model_list_mode", mode)
    return JSONResponse({"success": True, "mode": mode})


# ═══════════════════════════════════════════════
#  Image Generation (对齐 4000 官方 /v1/images/generations)
# ═══════════════════════════════════════════════

class ImageRequest(BaseModel):
    model: str
    prompt: str
    n: Optional[int] = 1
    size: Optional[str] = None
    response_format: Optional[str] = None
    user: Optional[str] = None


@app.post("/v1/images/generations")
@app.post("/images/generations")
async def image_generations(body: ImageRequest, request: Request):
    key_rec = await _auth_dependency(request)
    print(f"[REQ] key={key_rec.get('name') or key_rec['key_id'][:8]}  model={body.model}")

    # 检查模型权限
    allowed_models = json.loads(key_rec["models"] or "[]")
    if allowed_models and body.model not in allowed_models:
        raise HTTPException(status_code=403, detail=f"Model '{body.model}' not allowed for this API key")

    # 获取上游 provider_id
    provider_id = None
    providers = list_providers()
    for p in providers:
        if p["model_name"] == body.model:
            provider_id = p["id"]
            break

    try:
        router = _get_litellm_router()
        t0 = time.perf_counter()

        kwargs = {
            "model": body.model,
            "prompt": body.prompt,
        }
        if body.n is not None:
            kwargs["n"] = body.n
        if body.size is not None:
            kwargs["size"] = body.size
        if body.response_format is not None:
            kwargs["response_format"] = body.response_format
        if body.user is not None:
            kwargs["user"] = body.user

        response = await router.aimage_generation(**kwargs)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        if provider_id:
            update_upstream_status(provider_id, 'ok', '', '', latency_ms)
            # 成功计数由 AutoTuneCallback 统一处理

        add_log({
            "ts": time.time(),
            "api_key_id": key_rec["key_id"],
            "model": body.model,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": latency_ms,
            "status": "ok",
            "routing": json.dumps({"response_model": body.model}),
        })

        # 原样透传 litellm 响应，对齐 4000
        if isinstance(response, dict):
            return response
        elif hasattr(response, "model_dump"):
            return response.model_dump(exclude_none=True)
        else:
            return response

    except HTTPException:
        raise
    except Exception as e:
        err_msg = f"{type(e).__name__}: {str(e)}"
        error_code = _infer_error_code(e)
        error_status = _infer_error_status(e)
        if provider_id:
            update_upstream_status(provider_id, error_status, str(e)[:500], error_code)
        # 最终 fallback 全部失败：失败计数由 AutoTuneCallback 统一处理
        add_log({
            "ts": time.time(),
            "api_key_id": key_rec["key_id"],
            "model": body.model,
            "status": "error",
            "error": err_msg[:500],
            "routing": json.dumps({"response_model": body.model}),
        })
        http_code = 429 if error_code == '429' else 502
        raise HTTPException(status_code=http_code, detail=err_msg)


# ═══════════════════════════════════════════════
#  OpenAI Responses API Transparent Proxy (/v1/responses)
# ═══════════════════════════════════════════════
# litellm Router 不原生支持 Responses API，此处用 httpx 直连透传，
# 手动实现 fallback 链（复用 DB fallback 配置）。

def _http_status_to_upstream(code: int, err_text: str = "") -> str:
    """Map HTTP status code to upstream status string."""
    if code == 429:
        low = err_text.lower()
        if "tpm" in low or "token" in low:
            return "tpm_exceeded"
        return "rpm_busy"
    if code in (401, 403):
        return "invalid"
    if code == 408:
        return "timeout"
    return "error"


@app.post("/v1/responses")
@app.post("/responses")
async def responses_api(request: Request):
    """OpenAI Responses API 透传代理（手动 fallback，不经过 litellm Router）"""
    key_rec = await _auth_dependency(request)
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty request body")
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    model = body.get("model")
    if not model:
        raise HTTPException(status_code=400, detail="Missing 'model' field")

    # 模型权限检查
    allowed_models = json.loads(key_rec["models"] or "[]")
    if allowed_models and model not in allowed_models:
        raise HTTPException(status_code=403, detail=f"Model '{model}' not allowed for this API key")

    # 查找 primary provider — 先检查是否虚拟模型
    vm = get_virtual_model(model)
    providers = list_providers()

    def _resolve_to_providers(name):
        """将模型名解析为 provider 列表：先查虚拟模型，再查普通 provider。"""
        # 虚拟模型？展开成成员 providers
        fvm = get_virtual_model(name)
        if fvm and fvm["enabled"]:
            result = []
            for m in fvm.get("members", []):
                if not m.get("enabled", 1) or not m.get("provider_enabled", 1):
                    continue
                for p in providers:
                    if p["id"] == m["provider_id"] and p["enabled"] and p not in result:
                        result.append(p)
                        break
            return result
        # 普通 provider
        for p in providers:
            if p["model_name"] == name and p["enabled"]:
                return [p]
        for p in providers:
            if p["litellm_model"] == name and p["enabled"]:
                return [p]
        return []

    if vm and vm["enabled"] and vm.get("strategy") == "sequential_429_rotate":
        # 递进式负载均衡：按成员 sort_order 顺序尝试，遇到 429 将该成员移至末尾
        active_members = []
        for m in vm.get("members", []):
            if not m.get("enabled", 1) or not m.get("provider_enabled", 1):
                continue
            if is_member_paused(vm["id"], m["provider_id"]):
                print(f"[VM-PAUSE] Skipping paused member: vid={vm['id']} pid={m['provider_id']}")
                continue
            active_members.append(m)
        if not active_members:
            raise HTTPException(status_code=404, detail=f"Virtual model '{model}' has no enabled members")
        chain = []
        for m in active_members:
            p = next((pp for pp in providers if pp["id"] == m["provider_id"]), None)
            if p and p["enabled"] and p not in chain:
                chain.append(p)

        # 成员全部失败时，追加 Fallback 链
        fb_names = [f["fallback_model"] for f in list_enabled_fallbacks() if f["primary_model"] == model]
        for fb_name in fb_names:
            for p in _resolve_to_providers(fb_name):
                if p not in chain:
                    chain.append(p)
    else:
        # 普通模型：查找 primary provider
        primary = None
        for p in providers:
            if p["model_name"] == model and p["enabled"]:
                primary = p
                break
        if not primary:
            for p in providers:
                if p["litellm_model"] == model and p["enabled"]:
                    primary = p
                    break
        if not primary:
            raise HTTPException(status_code=404, detail=f"No enabled provider for model '{model}'")

        # 构建 fallback 链（复用 DB fallback 配置，支持 Fallback 目标是虚拟模型）
        fb_names = [f["fallback_model"] for f in list_enabled_fallbacks() if f["primary_model"] == model]
        fb_providers = []
        for fb_name in fb_names:
            for p in _resolve_to_providers(fb_name):
                if p not in fb_providers and p != primary:
                    fb_providers.append(p)

        chain = [primary] + fb_providers
    is_stream = body.get("stream", False)
    print(f"[REQ-RESP] key={key_rec.get('name') or key_rec['key_id'][:8]}  model={model}  stream={is_stream}  chain={[p['model_name'] for p in chain]}")

    t0 = time.perf_counter()
    last_error = None
    last_code = None

    for i, provider in enumerate(chain):
        api_base = (provider.get("api_base") or "").rstrip("/")
        upstream_url = f"{api_base}/responses"
        headers = {
            "Authorization": f"Bearer {provider['api_key']}",
            "Content-Type": "application/json",
        }
        timeout_val = int(provider.get("timeout") or 30)

        # 用上游真实模型名替换网关别名（litellm_model 格式: "openai/glm-5.2" -> "glm-5.2"）
        upstream_model = provider["litellm_model"]
        if "/" in upstream_model:
            upstream_model = upstream_model.split("/", 1)[1]
        upstream_body = dict(body)
        upstream_body["model"] = upstream_model

        try:
            if is_stream:
                # 流式：先发请求检查状态，200 才开始透传
                client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_val, connect=10))
                req = client.build_request("POST", upstream_url, json=upstream_body, headers=headers)
                resp = await client.send(req, stream=True)

                if resp.status_code == 200:
                    return await _responses_stream_passthrough(resp, client, provider, key_rec, model, t0)
                else:
                    err_bytes = await resp.aread()
                    await resp.aclose()
                    await client.aclose()
                    err_text = err_bytes.decode("utf-8", errors="replace")[:500]
                    last_error = err_text
                    last_code = str(resp.status_code)
                    st = _http_status_to_upstream(resp.status_code, err_text)
                    update_upstream_status(provider["id"], st, err_text, last_code, 0)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        print(f"[RESP-FB] {provider['model_name']} {resp.status_code}, trying next...")
                        # 递进式负载均衡：429/500 时将该成员移至末尾
                        if vm and vm.get("strategy") == "sequential_429_rotate" and resp.status_code in (429, 500):
                            print(f"[ROTATE] vid={vm['id']} pid={provider['id']} -> moved to end")
                            rotate_virtual_member_to_end(vm['id'], provider['id'])
                        continue
                    # 非 429/5xx 错误直接透传
                    try:
                        err_json = json.loads(err_text)
                    except Exception:
                        err_json = {"error": {"message": err_text}}
                    return JSONResponse(status_code=resp.status_code, content=err_json)
            else:
                # 非流式
                async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_val, connect=10)) as client:
                    resp = await client.post(upstream_url, json=upstream_body, headers=headers)

                if resp.status_code == 200:
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    data = resp.json()
                    usage = data.get("usage", {}) or {}
                    in_tok = usage.get("input_tokens", 0)
                    out_tok = usage.get("output_tokens", 0)
                    update_upstream_status(provider["id"], "ok", "", "", latency_ms)
                    record_success(provider["id"])
                    _record_success_event(provider["model_name"])
                    routing_info = {"response_model": data.get("model", model)}
                    if provider["model_name"] != model:
                        routing_info["fallback_count"] = 1
                        _record_fallback_event(model, provider["model_name"])
                    add_log({
                        "ts": time.time(),
                        "api_key_id": key_rec["key_id"],
                        "model": model,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "latency_ms": latency_ms,
                        "status": "ok",
                        "routing": json.dumps(routing_info, ensure_ascii=False),
                    })
                    print(f"[RESP-OK] {provider['model_name']} {latency_ms}ms in={in_tok} out={out_tok}")
                    return data
                else:
                    err_text = resp.text[:500]
                    last_error = err_text
                    last_code = str(resp.status_code)
                    st = _http_status_to_upstream(resp.status_code, err_text)
                    update_upstream_status(provider["id"], st, err_text, last_code, 0)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        print(f"[RESP-FB] {provider['model_name']} {resp.status_code}, trying next...")
                        # 递进式负载均衡：429/500 时将该成员移至末尾
                        if vm and vm.get("strategy") == "sequential_429_rotate" and resp.status_code in (429, 500):
                            print(f"[ROTATE] vid={vm['id']} pid={provider['id']} -> moved to end")
                            rotate_virtual_member_to_end(vm['id'], provider['id'])
                        continue
                    try:
                        err_json = resp.json()
                    except Exception:
                        err_json = {"error": {"message": resp.text}}
                    return JSONResponse(status_code=resp.status_code, content=err_json)

        except httpx.TimeoutException:
            last_error = f"Timeout ({timeout_val}s)"
            last_code = "408"
            update_upstream_status(provider["id"], "timeout", last_error, "408", 0)
            print(f"[RESP-FB] {provider['model_name']} timeout, trying next...")
            continue
        except Exception as e:
            last_error = f"{type(e).__name__}: {str(e)}"
            last_code = _infer_error_code(e)
            st = _infer_error_status(e)
            update_upstream_status(provider["id"], st, str(e)[:500], last_code, 0)
            print(f"[RESP-FB] {provider['model_name']} error: {last_error}, trying next...")
            continue

    # 全部失败
    add_log({
        "ts": time.time(),
        "api_key_id": key_rec["key_id"],
        "model": model,
        "status": "error",
        "error": (last_error or "All providers failed")[:500],
        "routing": json.dumps({"response_model": model}),
    })
    http_code = 429 if last_code == "429" else 502
    raise HTTPException(status_code=http_code, detail=(last_error or "All providers failed")[:500])


async def _responses_stream_passthrough(resp, client, provider, key_rec, model, t0):
    """透传上游 Responses API SSE 流，解析 usage 用于日志。"""
    from fastapi.responses import StreamingResponse

    async def generate():
        in_tok = 0
        out_tok = 0
        try:
            async for line in resp.aiter_lines():
                yield line + "\n"
                # 解析 SSE data 行提取 usage
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload and payload != "[DONE]":
                        try:
                            evt = json.loads(payload)
                            if evt.get("type") == "response.completed":
                                u = evt.get("response", {}).get("usage", {}) or {}
                                in_tok = u.get("input_tokens", 0)
                                out_tok = u.get("output_tokens", 0)
                        except Exception:
                            pass
        finally:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            update_upstream_status(provider["id"], "ok", "", "", latency_ms)
            record_success(provider["id"])
            _record_success_event(provider["model_name"])
            add_log({
                "ts": time.time(),
                "api_key_id": key_rec["key_id"],
                "model": model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "latency_ms": latency_ms,
                "status": "ok",
                "routing": json.dumps({"response_model": provider["model_name"]}),
            })
            print(f"[RESP-OK] {provider['model_name']} stream {latency_ms}ms in={in_tok} out={out_tok}")
            try:
                await resp.aclose()
            except Exception:
                pass
            try:
                await client.aclose()
            except Exception:
                pass

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ═══════════════════════════════════════════════
#  Web Admin UI
# ═══════════════════════════════════════════════

# Admin auth: simple config-based key
ADMIN_USER = os.environ.get("ADMIN_USER", "YOUR_ADMIN_USER")
ADMIN_PASS = os.environ.get("ADMIN_PASS", "YOUR_ADMIN_PASSWORD")
ADMIN_SESSION_SECRET = os.environ.get("ADMIN_SESSION_SECRET", "YOUR_SESSION_SECRET")


def _admin_auth(request: Request) -> bool:
    """Basic Auth 或 Session Cookie 任一通过即可"""
    # 1) Session cookie（浏览器登录页签发）
    sess = request.cookies.get("admin_session")
    if sess:
        try:
            import hmac, hashlib
            ts_str, sig = sess.split(".", 1)
            expect = hmac.new(ADMIN_SESSION_SECRET.encode(), ts_str.encode(), hashlib.sha256).hexdigest()
            if hmac.compare_digest(sig, expect):
                # 有效期 7 天
                if time.time() - float(ts_str) < 7 * 86400:
                    return True
        except Exception:
            pass
    # 2) Basic Auth（脚本/接口兼容）
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Basic "):
        return False
    import base64
    try:
        decoded = base64.b64decode(auth[6:]).decode()
        user, passwd = decoded.split(":", 1)
        return user == ADMIN_USER and passwd == ADMIN_PASS
    except Exception:
        return False


def _require_admin(request: Request):
    if not _admin_auth(request):
        # 浏览器导航：跳转自绘暗色登录页（避免原生 Basic 弹窗白底）
        accept = request.headers.get("accept", "")
        wants_html = "text/html" in accept
        is_api = request.url.path.startswith("/admin/") and any(
            request.url.path.endswith(seg) for seg in (
                "recent-events", "success-events", "virtual-member-status",
            )
        )
        if wants_html and not is_api:
            raise HTTPException(status_code=302, detail="login",
                                headers={"Location": "/admin/login"})
        raise HTTPException(status_code=401, detail="Unauthorized",
                            headers={"WWW-Authenticate": "Basic"})


# ── 登录 / 登出（自绘暗色页，替代原生 Basic 弹窗）──
import hmac as _hmac, hashlib as _hashlib


def _make_session_cookie() -> str:
    ts = str(int(time.time()))
    sig = _hmac.new(ADMIN_SESSION_SECRET.encode(), ts.encode(), _hashlib.sha256).hexdigest()
    return f"{ts}.{sig}"


_LOGIN_PAGE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Gateway 登录</title>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#3ecf8e; }
  * { box-sizing:border-box; }
  body { margin:0; height:100vh; display:flex; align-items:center; justify-content:center;
         background:var(--bg); color:var(--text); font-family:-apple-system,"Segoe UI",Roboto,"Microsoft YaHei",sans-serif; }
  .card { width:360px; background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:32px; }
  h1 { font-size:18px; margin:0 0 4px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:24px; }
  label { display:block; font-size:12px; color:var(--muted); margin:14px 0 6px; }
  input { width:100%; padding:10px 12px; background:var(--bg); border:1px solid var(--border); border-radius:8px;
          color:var(--text); font-size:14px; outline:none; }
  input:focus { border-color:var(--accent); }
  button { width:100%; margin-top:24px; padding:11px; background:var(--accent); color:#03130c; font-weight:600;
           border:none; border-radius:8px; font-size:14px; cursor:pointer; }
  button:hover { filter:brightness(1.1); }
  .err { margin-top:16px; color:#f85149; font-size:13px; display:none; }
</style></head>
<body><form class="card" method="POST" action="/admin/login" id="f">
  <h1>LLM Gateway</h1>
  <div class="sub">管理控制台 · 请登录</div>
  <label>用户名</label>
  <input name="username" autocomplete="username" autofocus required>
  <label>密码</label>
  <input name="password" type="password" autocomplete="current-password" required>
  <button type="submit">登录</button>
  <div class="err" id="e">用户名或密码错误</div>
</form>
<script>
  const q = new URLSearchParams(location.search);
  if (q.get("err") === "1") document.getElementById("e").style.display = "block";
</script>
</body></html>"""


@app.get("/admin/login")
async def admin_login_page():
    return HTMLResponse(content=_LOGIN_PAGE)


@app.post("/admin/login")
async def admin_login_submit(username: str = Form(...), password: str = Form(...)):
    if username == ADMIN_USER and password == ADMIN_PASS:
        resp = RedirectResponse(url="/admin", status_code=303)
        resp.set_cookie(
            "admin_session", _make_session_cookie(),
            max_age=7 * 86400, httponly=True, samesite="lax", path="/",
        )
        return resp
    return RedirectResponse(url="/admin/login?err=1", status_code=303)


@app.get("/admin/logout")
async def admin_logout():
    resp = RedirectResponse(url="/admin/login", status_code=303)
    resp.delete_cookie("admin_session", path="/")
    return resp


@app.get("/admin", response_class=HTMLResponse)
async def admin_index(request: Request):
    _require_admin(request)
    chain = _router_chain_info
    return HTMLResponse(content=_render("index.html", {
        "provider_count": len(list_providers()),
        "key_count": len(list_api_keys()),
        "log_count": len(list_logs(10)),
        "model_list_mode": get_setting("model_list_mode", "all"),
        "max_chain": chain.get("max_chain", 0),
        "num_retries": chain.get("num_retries", 0),
        "chain_detail": chain.get("chain_detail", ""),
    }))


# ── API Keys 管理 ──

@app.get("/admin/api-keys", response_class=HTMLResponse)
async def admin_api_keys(request: Request):
    _require_admin(request)
    keys = list_api_keys()
    for k in keys:
        k["models_display"] = ", ".join(json.loads(k["models"])) if k["models"] and k["models"] != "[]" else "All"
    return HTMLResponse(content=_render("api_keys.html", {
        "keys": keys,
    }))


@app.post("/admin/api-keys/create")
async def admin_create_api_key(
    request: Request,
    name: str = Form(""),
    models: str = Form(""),
    rpm_limit: int = Form(0),
    tpm_limit: int = Form(0),
):
    _require_admin(request)
    models_list = [m.strip() for m in models.split(",") if m.strip()] if models else []
    key = create_api_key(name, models_list, rpm_limit, tpm_limit)
    return JSONResponse({
        "success": True,
        "api_key": key["api_key"],
        "key_id": key["key_id"],
        "message": f"Created API Key: {key['api_key'][:20]}..."
    })


@app.post("/admin/api-keys/{key_id}/toggle")
async def admin_toggle_api_key(request: Request, key_id: str):
    _require_admin(request)
    key = None
    for k in list_api_keys():
        if k["key_id"] == key_id:
            key = k
            break
    if not key:
        raise HTTPException(404)
    update_api_key(key_id, enabled=0 if key["enabled"] else 1)
    return RedirectResponse(url="/admin/api-keys", status_code=303)


@app.post("/admin/api-keys/{key_id}/delete")
async def admin_delete_api_key(request: Request, key_id: str):
    _require_admin(request)
    delete_api_key(key_id)
    return RedirectResponse(url="/admin/api-keys", status_code=303)


# ── Providers 管理 ──

@app.get("/admin/providers", response_class=HTMLResponse)
async def admin_providers(request: Request):
    _require_admin(request)
    providers = list_providers()
    fallbacks = list_fallbacks()
    # 构建 fallback map：{ primary_model: [{name, enabled, row_id}, ...] }
    # 同时生成生图模型名称查找表
    img_models = {p["model_name"] for p in providers if p.get("model_type") == 1}
    fb_map = {}
    for f in fallbacks:
        fb_map.setdefault(f["primary_model"], []).append({
            "name": f["fallback_model"],
            "enabled": f.get("enabled", 1),
            "id": f["id"],
            "is_img": f["fallback_model"] in img_models,
        })
    from auto_tune import SUCCESS_THRESHOLD
    virtual_models = list_virtual_models()
    return HTMLResponse(content=_render("providers.html", {
        "providers": providers,
        "resources": list_provider_resources(),
        "litellm_presets": list_resource_presets("litellm"),
        "api_base_presets": list_resource_presets("api_base"),
        "api_key_presets": list_resource_presets("api_key"),
        "fallbacks": fb_map,
        "success_threshold": SUCCESS_THRESHOLD,
        "provider_count": len(providers),
        "img_models": img_models,
        "virtual_models": virtual_models,
        "paused_members": get_active_pauses(),
    }))


@app.post("/admin/providers/create")
async def admin_create_provider(
    request: Request,
    model_name: str = Form(...),
    litellm_model: str = Form(...),
    api_base: str = Form(""),
    api_key: str = Form(""),
    rpm: int = Form(0),
    tpm: int = Form(0),
    stream: int = Form(0),
    extra_params: str = Form("{}"),
    sort_order: int = Form(0),
    rpm_auto: int = Form(0),
    timeout: int = Form(20),
    model_type: int = Form(0),
):
    _require_admin(request)
    extra = json.loads(extra_params) if extra_params else {}
    create_provider({
        "model_name": model_name,
        "litellm_model": litellm_model,
        "api_base": api_base,
        "api_key": api_key,
        "rpm": rpm,
        "tpm": tpm,
        "stream": stream,
        "extra_params": extra,
        "sort_order": sort_order,
        "rpm_auto": rpm_auto,
        "timeout": timeout,
        "model_type": model_type,
    })
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers", status_code=303)


@app.post("/admin/providers/{pid}/edit")
async def admin_edit_provider(
    request: Request,
    pid: int,
    model_name: str = Form(...),
    litellm_model: str = Form(...),
    api_base: str = Form(""),
    api_key: str = Form(""),
    rpm: int = Form(0),
    tpm: int = Form(0),
    stream: int = Form(0),
    extra_params: str = Form("{}"),
    sort_order: int = Form(0),
    rpm_auto: int = Form(0),
    timeout: int = Form(20),
    model_type: int = Form(0),
):
    _require_admin(request)
    extra = json.loads(extra_params) if extra_params else {}
    update_provider(pid, **{
        "model_name": model_name,
        "litellm_model": litellm_model,
        "api_base": api_base,
        "api_key": api_key,
        "rpm": rpm,
        "tpm": tpm,
        "stream": stream,
        "extra_params": extra,
        "sort_order": sort_order,
        "rpm_auto": rpm_auto,
        "timeout": timeout,
        "model_type": model_type,
    })
    global _litellm_router
    _litellm_router = None  # 清缓存，下次请求重建 Router
    return RedirectResponse(url="/admin/providers", status_code=303)


@app.post("/admin/providers/{pid}/toggle")
async def admin_toggle_provider(request: Request, pid: int):
    _require_admin(request)
    for p in list_providers():
        if p["id"] == pid:
            new_enabled = 0 if p["enabled"] else 1
            update_provider(pid, enabled=new_enabled)
            # 同步虚拟模型成员启用状态
            sync_member_enabled_with_provider(pid, bool(new_enabled))
            break
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers", status_code=303)


# ── Provider Resources API (资源预设) ──

@app.get("/admin/api/provider-resources")
async def api_list_provider_resources(request: Request):
    """列出所有资源预设"""
    _require_admin(request)
    return JSONResponse({"resources": list_provider_resources()})


@app.post("/admin/api/provider-resources")
async def api_create_provider_resource(request: Request):
    """创建资源预设"""
    _require_admin(request)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Expect JSON body")
    name = body.get("name", "").strip()
    litellm_model = body.get("litellm_model", "").strip()
    api_base = body.get("api_base", "").strip()
    api_key = body.get("api_key", "").strip()
    if not name or not litellm_model:
        raise HTTPException(400, "name 和 litellm_model 为必填项")
    res = create_provider_resource(name, litellm_model, api_base, api_key)
    return JSONResponse({"success": True, "resource": res})


@app.post("/admin/api/provider-resources/{rid}")
async def api_update_provider_resource(request: Request, rid: int):
    """更新资源预设"""
    _require_admin(request)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Expect JSON body")
    res = update_provider_resource(
        rid,
        name=body.get("name"),
        litellm_model=body.get("litellm_model"),
        api_base=body.get("api_base"),
        api_key=body.get("api_key"),
    )
    if not res:
        raise HTTPException(404, "Resource not found")
    return JSONResponse({"success": True, "resource": res})


@app.delete("/admin/api/provider-resources/{rid}")
async def api_delete_provider_resource(request: Request, rid: int):
    """删除资源预设"""
    _require_admin(request)
    ok = delete_provider_resource(rid)
    if not ok:
        raise HTTPException(404, "Resource not found")
    return JSONResponse({"success": True})


@app.post("/admin/api/provider-resources/{rid}/import")
async def api_import_resource_to_form(request: Request, rid: int):
    """导入资源到添加模型表单（返回资源数据供前端填充）"""
    _require_admin(request)
    res = get_provider_resource(rid)
    if not res:
        raise HTTPException(404, "Resource not found")
    masked_key = res["api_key"][:4] + "****" + res["api_key"][-4:] if len(res["api_key"]) > 8 else "****"
    return JSONResponse({
        "success": True,
        "resource": {
            "litellm_model": res["litellm_model"],
            "api_base": res["api_base"],
            "api_key": masked_key,
        }
    })

# ── Three-category Resource Presets API ──

@app.get("/admin/api/resource-presets")
async def api_list_all_resource_presets(request: Request):
    """列出三类资源预设"""
    _require_admin(request)
    return JSONResponse({
        "litellm": list_resource_presets("litellm"),
        "api_base": list_resource_presets("api_base"),
        "api_key": list_resource_presets("api_key"),
    })

@app.post("/admin/api/resource-presets/{category}")
async def api_create_resource_preset(request: Request, category: str):
    """创建指定类别的资源预设"""
    _require_admin(request)
    if category not in ("litellm", "api_base", "api_key"):
        raise HTTPException(400, "Invalid category")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Expect JSON body")
    name = body.get("name", "").strip()
    value = body.get("value", "").strip()
    if not name or not value:
        raise HTTPException(400, "name 和 value 为必填项")
    res = create_resource_preset(category, name, value)
    return JSONResponse({"success": True, "preset": res})

@app.post("/admin/api/resource-presets/{category}/{rid}")
async def api_update_resource_preset(request: Request, category: str, rid: int):
    """更新指定类别的资源预设"""
    _require_admin(request)
    if category not in ("litellm", "api_base", "api_key"):
        raise HTTPException(400, "Invalid category")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Expect JSON body")
    res = update_resource_preset(category, rid, name=body.get("name"), value=body.get("value"))
    if not res:
        raise HTTPException(404, "Preset not found")
    return JSONResponse({"success": True, "preset": res})

@app.delete("/admin/api/resource-presets/{category}/{rid}")
async def api_delete_resource_preset(request: Request, category: str, rid: int):
    """删除指定类别的资源预设"""
    _require_admin(request)
    if category not in ("litellm", "api_base", "api_key"):
        raise HTTPException(400, "Invalid category")
    ok = delete_resource_preset(category, rid)
    if not ok:
        raise HTTPException(404, "Preset not found")
    return JSONResponse({"success": True})

@app.post("/admin/providers/{pid}/delete")
async def admin_delete_provider(request: Request, pid: int):
    _require_admin(request)
    delete_provider(pid)
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers", status_code=303)


# 生图测试：随机 prompt 池 + 最近一次生成图的内存缓存（供缩略图预览）
_IMAGE_TEST_PROMPTS = [
    "a cute cat wearing a tiny wizard hat, studio lighting",
    "a red panda surfing a giant wave, cinematic",
    "a futuristic city skyline at sunset, neon reflections",
    "an astronaut planting a flower on the moon, detailed",
    "a steampunk mechanical owl, brass gears, warm light",
    "a tiny robot watering a bonsai tree in a greenhouse",
    "a fox curled up on a stack of old books, cozy",
    "a hot air balloon shaped like a jellyfish, pastel sky",
]
# provider_id -> {"fmt": str, "bytes": bytearray}  仅保存最近一次；大图只留头部省内存
_image_preview_cache: dict = {}
_IMAGE_PREVIEW_MAX_BYTES = 1 << 20  # 1MB


def _preview_token(pid: int, ts: int) -> str:
    """短时签名 token，让 <img> 能在不带 Basic Auth 的情况下拉取预览图。
    注意：签名密钥必须进程内稳定，否则 mint 与 verify 会生成不同 token。"""
    import hashlib as _h
    return _h.sha256(f"{pid}:{ts}:{ADMIN_SESSION_SECRET}".encode()).hexdigest()[:16]

def _verify_preview_token(pid: int, ts: int, tok: str) -> bool:
    import time as _tt
    # 有效期 30 分钟
    if abs(_tt.time() - ts) > 1800:
        return False
    return _preview_token(pid, ts) == (tok or "")





@app.post("/admin/providers/{pid}/test")
async def admin_test_provider(request: Request, pid: int, timeout: int = Query(30)):
    """测试上游远程模型是否可用（通过 litellm 路由，与实际调用一致）"""
    _require_admin(request)
    provider = None
    for p in list_providers():
        if p["id"] == pid:
            provider = p
            break
    if not provider:
        raise HTTPException(404, "Provider not found")

    is_image_model = provider.get("model_type") == 1

    async def _do_test():
        t0 = time.perf_counter()
        import litellm

        # 构建通用参数
        base_url = None
        if provider.get("api_base"):
            base_url = provider["api_base"].rstrip("/")
            if base_url.endswith("/chat/completions"):
                base_url = base_url[: -len("/chat/completions")]
        api_key = provider.get("api_key") or None

        if is_image_model:
            # ── 生图模型测试：直接用 httpx 调 /v1/images/generations，和 OpenAI SDK 行为一致 ──
            if not base_url or not api_key:
                return {"status": "error", "code": 0, "latency_ms": 0,
                        "detail": "api_base 或 api_key 为空"}
            try:
                async with httpx.AsyncClient(timeout=test_timeout) as _client:
                    import random
                    prompt = random.choice(_IMAGE_TEST_PROMPTS)
                    body = {
                        "model": provider["litellm_model"].split("/")[-1],
                        "prompt": prompt,
                        "size": "2048x2048",
                        "n": 1,
                    }
                    resp = await _client.post(
                        f"{base_url}/images/generations",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=body,
                    )
                    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                    if resp.status_code == 200:
                        data = resp.json()
                        item = data.get("data", [{}])[0]
                        url = item.get("url", "")
                        b64 = item.get("b64_json", "")
                        fmt = data.get("output_format", "png") or "png"
                        if url:
                            return {"status": "ok", "code": 200, "latency_ms": latency_ms,
                                    "detail": f"生图成功 ({latency_ms}ms) URL已返回「{prompt}」",
                                    "preview_url": url}
                        elif b64:
                            import base64 as _b64, time as _t
                            try:
                                raw = _b64.b64decode(b64)
                                _image_preview_cache[pid] = {
                                    "fmt": fmt,
                                    "bytes": raw,
                                    "ts": _t.time(),
                                }
                            except Exception:
                                pass
                            _ts = int(_t.time())
                            _tok = _preview_token(pid, _ts)
                            return {"status": "ok", "code": 200, "latency_ms": latency_ms,
                                    "detail": f"生图成功 ({latency_ms}ms) base64({fmt},{len(b64)//1024}KB)「{prompt}」",
                                    "preview_url": f"/admin/providers/{pid}/preview?ts={_ts}&tok={_tok}"}
                        else:
                            return {"status": "ok", "code": 200, "latency_ms": latency_ms,
                                    "detail": f"生图成功 ({latency_ms}ms) 但未返回图像数据"}
                    else:
                        err_text = resp.text[:500]
                        return {"status": "error", "code": resp.status_code, "latency_ms": latency_ms,
                                "detail": f"HTTP {resp.status_code}: {err_text}"}
            except httpx.TimeoutException:
                return {"status": "error", "code": 408, "latency_ms": 0, "detail": f"请求超时（{test_timeout}s）"}
            except Exception as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {"status": "error", "code": 0, "latency_ms": latency_ms,
                        "detail": f"{type(e).__name__}: {str(e)[:500]}"}
        else:
            # ── 对话模型测试：调用 chat/completions ──
            kwargs = {
                "model": provider["litellm_model"],
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 5,
                "temperature": 0,
            }
            # 与真实调用路径保持一致：moonshot/* 等上游只接受固定 temperature
            _force_supported_temperature(kwargs, provider["litellm_model"])
            if base_url:
                kwargs["base_url"] = base_url
            if api_key:
                kwargs["api_key"] = api_key
            if provider.get("api_version"):
                kwargs["api_version"] = provider["api_version"]
            try:
                response = await litellm.acompletion(**kwargs)
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                usage = getattr(response, "usage", None)
                info = ""
                if usage:
                    info = f" in={getattr(usage, 'prompt_tokens', '')} out={getattr(usage, 'completion_tokens', '')}"
                return {"status": "ok", "code": 200, "latency_ms": latency_ms,
                        "detail": f"连接成功 ({latency_ms}ms){info}"}
            except litellm.exceptions.RateLimitError as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {"status": "error", "code": 429, "latency_ms": latency_ms, "detail": f"限流: {str(e)[:500]}"}
            except litellm.exceptions.NotFoundError as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {"status": "error", "code": 404, "latency_ms": latency_ms, "detail": f"模型不存在: {str(e)[:500]}"}
            except litellm.exceptions.AuthenticationError as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {"status": "error", "code": 401, "latency_ms": latency_ms, "detail": f"认证失败: {str(e)[:500]}"}
            except litellm.exceptions.ContextWindowExceededError as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {"status": "error", "code": 413, "latency_ms": latency_ms, "detail": f"上下文超限: {str(e)[:500]}"}
            except Exception as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                return {"status": "error", "code": 0, "latency_ms": latency_ms,
                        "detail": f"{type(e).__name__}: {str(e)[:500]}"}

    # 生图模型超时默认更长（provider 配置 timeout > 0 时优先用）
    test_timeout = timeout
    if is_image_model:
        pt = provider.get("timeout") or 0
        test_timeout = max(timeout, pt) if pt > 0 else 120

    try:
        import asyncio
        result = await asyncio.wait_for(_do_test(), timeout=test_timeout)
    except asyncio.TimeoutError:
        result = {"status": "error", "code": 408, "latency_ms": 0, "detail": f"请求超时（{test_timeout}s）"}
    # 手动测试仅刷新状态标签（ok/rpm_busy/invalid/timeout/error），不累加调用计数。
    # 避免“测试 200 但状态灯仍卡 rpm_busy”的脱节：测试结果直接驱动状态灯。
    def _test_status_label(code: int) -> str:
        c = str(code or "")
        if c == "429":
            return "rpm_busy"
        if c in ("401", "403"):
            return "invalid"
        if c == "408":
            return "timeout"
        if c in ("500", "502", "503"):
            return "error"
        return "error"
    if result.get("code") == 200:
        refresh_upstream_status_label(provider["id"], "ok", "", "", int(result.get("latency_ms") or 0))
    else:
        refresh_upstream_status_label(provider["id"], _test_status_label(result.get("code")), result.get("detail") or "", str(result.get("code") or ""), 0)
    return JSONResponse(result)


@app.get("/admin/providers/{pid}/preview")
async def admin_provider_preview(request: Request, pid: int, ts: int = 0, tok: str = ""):
    """返回最近一次生图测试的图片二进制。鉴权二选一：
    1) 标准 Basic Auth；2) 短时签名 token（<img> 标签无法带 Authorization 时使用，30 分钟有效）。"""
    if not _admin_auth(request) and not (ts and tok and _verify_preview_token(pid, ts, tok)):
        raise HTTPException(status_code=401, detail="Unauthorized",
                            headers={"WWW-Authenticate": "Basic"})
    cache = _image_preview_cache.get(pid)
    if not cache or not cache.get("bytes"):
        raise HTTPException(404, "No preview available")
    fmt = (cache.get("fmt") or "png").lower()
    mime = "image/jpeg" if fmt in ("jpg", "jpeg") else "image/png"
    raw = cache["bytes"]
    return Response(content=raw, media_type=mime,
                    headers={"Cache-Control": "no-store", "Content-Length": str(len(raw))})



@app.post("/admin/fallbacks/set")
async def admin_set_fallback(
    request: Request,
    primary: str = Form(...),
    fallbacks: str = Form(""),
):
    _require_admin(request)
    fb_list = [f.strip() for f in fallbacks.split(",") if f.strip()]
    if fb_list:
        set_fallback(primary, fb_list)
    else:
        delete_fallback(primary)
    return RedirectResponse(url="/admin/providers#fallbacks", status_code=303)


@app.post("/admin/fallbacks/delete")
async def admin_delete_fallback(
    request: Request,
    primary: str = Form(...),
):
    _require_admin(request)
    delete_fallback(primary)
    return RedirectResponse(url="/admin/providers#fallbacks", status_code=303)


@app.post("/admin/fallbacks/toggle")
async def admin_toggle_fallback(
    request: Request,
    row_id: int = Form(...),
    enabled: int = Form(1),
):
    """启用/禁用单条 fallback 规则；改后清 Router 缓存，下次请求重建生效。"""
    _require_admin(request)
    toggle_fallback(row_id, bool(enabled))
    global _litellm_router
    _litellm_router = None  # 清缓存，下次请求重建 Router
    return RedirectResponse(url="/admin/providers#fallbacks", status_code=303)


# ── Virtual Models ──

_err_msg = ""

def _parse_members(members_str: str):
    """解析成员列表，支持 provider_id 或 model_name，兼容中英文逗号。
    返回 list[dict] 或 None（出错时设全局 _err_msg）。
    """
    global _err_msg
    if not members_str.strip():
        return []
    # 兼容中文逗号、分号、空格分隔
    import re
    parts = re.split(r'[,，;；\s]+', members_str.strip())
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return []

    providers = list_providers()
    name_to_id = {p["model_name"]: p["id"] for p in providers}

    member_list = []
    for i, part in enumerate(parts):
        weight = 1
        if ":" in part or "：" in part:
            # 支持 pid:weight 或 model_name:weight
            sep = ":" if ":" in part else "："
            name_part, w_str = part.split(sep, 1)
            name_part = name_part.strip()
            weight = int(w_str.strip())
        else:
            name_part = part

        # 判断是数字(provider_id) 还是模型名
        if name_part.isdigit():
            pid = int(name_part)
            # 验证 provider_id 存在
            if not any(p["id"] == pid for p in providers):
                _err_msg = f"provider_id {pid} 不存在"
                return None
        else:
            # 模型名查找 provider_id
            pid = name_to_id.get(name_part)
            if pid is None:
                _err_msg = f"找不到模型 '{name_part}'，请检查名称是否与上游模型列表一致"
                return None
        member_list.append({"provider_id": pid, "weight": weight, "sort_order": i, "enabled": True})
    return member_list


@app.post("/admin/virtual-models/create")
async def admin_create_virtual_model(
    request: Request,
    name: str = Form(...),
    strategy: str = Form("round_robin"),
    members: str = Form(""),
):
    import sqlite3
    _require_admin(request)
    # 检查同名是否已存在
    from db import get_virtual_model
    if get_virtual_model(name):
        return RedirectResponse(url=f"/admin/providers#virtual?error={name} 已存在，请使用编辑", status_code=303)
    try:
        vm = create_virtual_model(name, strategy)
    except sqlite3.IntegrityError:
        return RedirectResponse(url=f"/admin/providers#virtual?error={name} 已存在", status_code=303)
    member_list = _parse_members(members)
    if member_list is None:
        return RedirectResponse(url=f"/admin/providers#virtual?error={_err_msg}", status_code=303)
    if member_list:
        set_virtual_model_members(vm["id"], member_list)
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers#virtual", status_code=303)


@app.post("/admin/virtual-models/{vid}/edit")
async def admin_edit_virtual_model(
    request: Request,
    vid: int,
    name: str = Form(...),
    strategy: str = Form("round_robin"),
    members: str = Form(""),
):
    import sqlite3
    _require_admin(request)
    # 检查改名冲突
    from db import get_virtual_model
    vm_by_name = get_virtual_model(name)
    if vm_by_name and vm_by_name["id"] != vid:
        return RedirectResponse(url=f"/admin/providers#virtual?error={name} 已被其他虚拟模型使用", status_code=303)
    update_virtual_model(vid, name=name, strategy=strategy)
    member_list = _parse_members(members)
    if member_list is None:
        return RedirectResponse(url=f"/admin/providers#virtual?error={_err_msg}", status_code=303)
    set_virtual_model_members(vid, member_list)
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers#virtual", status_code=303)


@app.post("/admin/virtual-models/{vid}/toggle")
async def admin_toggle_virtual_model(request: Request, vid: int):
    _require_admin(request)
    for vm in list_virtual_models():
        if vm["id"] == vid:
            update_virtual_model(vid, enabled=0 if vm["enabled"] else 1)
            break
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers#virtual", status_code=303)


@app.post("/admin/virtual-models/{vid}/delete")
async def admin_delete_virtual_model(request: Request, vid: int):
    _require_admin(request)
    delete_virtual_model(vid)
    global _litellm_router
    _litellm_router = None
    return RedirectResponse(url="/admin/providers#virtual", status_code=303)


# ── Logs ──

@app.get("/admin/logs", response_class=HTMLResponse)
async def admin_logs(request: Request, limit: int = Query(100)):
    _require_admin(request)
    logs = list_logs(limit)
    return HTMLResponse(content=_render("logs.html", {
        "logs": logs,
        "limit": limit,
    }))


# ── Stats ──

@app.get("/admin/stats", response_class=HTMLResponse)
async def admin_stats(request: Request):
    _require_admin(request)
    summary = get_stats_summary()
    by_key = get_stats_by_key()
    hourly = get_stats_hourly(24)
    by_api_model = get_stats_by_model()          # 客户端请求模型名
    by_upstream_model = get_stats_by_actual_model()  # 实际上游部署模型名
    return HTMLResponse(content=_render("stats.html", {
        "summary": summary,
        "by_key": by_key,
        "hourly": hourly,
        "by_api_model": by_api_model,
        "by_upstream_model": by_upstream_model,
        "stats_json": json.dumps({
            "summary": summary,
            "by_key": by_key,
            "hourly": hourly,
            "by_api_model": by_api_model,
            "by_upstream_model": by_upstream_model,
        }, ensure_ascii=False),
    }))


# ── Upstream Status ──

@app.get("/admin/upstream", response_class=HTMLResponse)
async def admin_upstream(request: Request):
    _require_admin(request)
    upstreams = list_upstream_status()
    counts = get_upstream_summary()
    return HTMLResponse(content=_render("upstream.html", {
        "upstreams": upstreams,
        "counts": counts,
        "ts_to_str": lambda ts: datetime.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S") if ts else "-",
    }))


@app.post("/admin/logs/clear")
async def admin_clear_logs(request: Request):
    _require_admin(request)
    clear_logs()
    return RedirectResponse(url="/admin/logs", status_code=303)


# ── Export / Import ──

@app.get("/admin/export")
async def admin_export(request: Request):
    _require_admin(request)
    data = {
        "providers": list_providers(),
        "fallbacks": list_fallbacks(),
        "api_keys": [
            {k: v for k, v in kk.items() if k != "api_key"}
            for kk in list_api_keys()
        ],
    }
    return JSONResponse(data)


@app.post("/admin/import")
async def admin_import(request: Request):
    _require_admin(request)
    body = await request.json()
    count = 0
    for p in body.get("providers", []):
        p_copy = {k: v for k, v in p.items() if k in ("model_name", "litellm_model", "api_base", "api_key", "rpm", "tpm", "stream")}
        p_copy["extra_params"] = json.loads(p.get("extra_params", "{}"))
        p_copy["sort_order"] = p.get("sort_order", 0)
        create_provider(p_copy)
        count += 1
    return JSONResponse({"success": True, "imported": count})


# ═══════════════════════════════════════════════
#  Auto Tune (自动调优)
# ═══════════════════════════════════════════════

@app.get("/admin/auto-tune")
async def admin_auto_tune(request: Request):
    _require_admin(request)
    return get_all_auto_tune()


@app.post("/admin/auto-tune/{pid}/reset")
async def admin_auto_tune_reset(pid: int, request: Request):
    _require_admin(request)
    # 先查名字，失败时提示用
    from db import get_provider
    prov = get_provider(pid)
    name = prov["model_name"] if prov else str(pid)
    ok = reset_auto_tune(pid)
    if not ok:
        raise HTTPException(status_code=404, detail=f"{name}: 没有找到 auto_tune 记录或无需清理")
    return {"status": "ok", "model_name": name, "message": f"{name} 的 RPM 已重置为原始值（自动模式已关闭）"}


@app.post("/admin/auto-tune/{pid}/clear")
async def admin_auto_tune_clear(pid: int, request: Request):
    """清除该 provider 的自动调优记录，恢复原始值，关闭自动模式"""
    _require_admin(request)
    ok = clear_auto_tune(pid)
    if not ok:
        raise HTTPException(status_code=404, detail="Provider not found in auto_tune")
    return {"status": "ok", "message": "Cleared auto-tune state"}


@app.post("/admin/auto-tune/clear-all")
async def admin_auto_tune_clear_all(request: Request):
    """清除所有 provider 的自动调优记录，恢复原始值，关闭自动模式"""
    _require_admin(request)
    n = clear_all_auto_tune()
    # 清除 Router 单例，下次请求重建（清除缓存的 rpm 配置）
    global _litellm_router
    _litellm_router = None
    return {"status": "ok", "message": f"Cleared {n} auto-tune records, Router cache reset"}


# ═══════════════════════════════════════════════
#  Startup
# ═══════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    # litellm 库 import 时自行添加 handler 导致双份日志
    # 在此强制清除所有 handler 并重建唯一一个
    _lite_fmt = "%(asctime)s - %(name)s:%(levelname)s: %(filename)s:%(lineno)d - %(message)s"
    _lite_datefmt = "%H:%M:%S"
    _uv_fmt = "%(levelname)s: %(message)s"

    def _reset(name, fmt, level=logging.INFO):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter(fmt, datefmt=_lite_datefmt if fmt == _lite_fmt else None))
        lg.addHandler(h)
        lg.setLevel(level)
        lg.propagate = False

    # LiteLLM 业务日志 — 时间戳格式
    for n in ["LiteLLM", "LiteLLM Proxy", "LiteLLM Router", "litellm"]:
        _reset(n, _lite_fmt)
    # uvicorn 启动/错误 — 原生 "INFO: ..." 格式
    for n in ["uvicorn", "uvicorn.error"]:
        _reset(n, _uv_fmt)
    # uvicorn access — 时间戳格式
    _reset("uvicorn.access", _lite_fmt)
    # 抑制噪音库
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


    init_db()
    init_auto_tune()
    _fix_litellm_loggers()
    import os
    pid = os.getpid()


    # 若无任何 provider，写入默认配置
    if not list_providers():
        # 从 DB 获取默认配置
        pass


# ═══════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════

def main():
    print("=" * 55)
    print("  LLM Gateway — LiteLLM 管理服务")
    print("  Proxy:  http://localhost:4000/v1/chat/completions")
    print("  Admin:  http://localhost:4000/admin")
    print("  Login:  admin / YOUR_ADMIN_PASSWORD")
    print("  Config: D:\\0.litellm\\llm_gateway\\gateway.db")
    print("=" * 55)

    import json as _json
    _cfg_path = os.path.join(str(_APP_DIR), "config.json")
    if os.path.exists(_cfg_path):
        with open(_cfg_path, encoding="utf-8") as _f:
            _cfg = _json.load(_f)
    else:
        _cfg = {}
    workers = int(_cfg.get("workers", 1))
    host = str(_cfg.get("host", "0.0.0.0"))
    port = int(_cfg.get("port", 4000))
    print(f"  Workers: {workers}")
    uvicorn.run(
        "proxy:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
        reload=False,
    )


if __name__ == "__main__":
    main()