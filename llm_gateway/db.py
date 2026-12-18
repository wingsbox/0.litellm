"""
SQLite database manager for LLM Gateway.
Stores API keys (client-facing) and model configurations (upstream providers).
"""
import sqlite3
import json
import os
import secrets
import time
from pathlib import Path

# PyInstaller compatibility: DB goes next to the EXE (writable location)
import sys as _sys
if getattr(_sys, 'frozen', False):
    DB_PATH = str(Path(_sys.executable).parent / "gateway.db")
else:
    DB_PATH = str(Path(__file__).parent / "gateway.db")


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    conn = get_conn()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS api_keys (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        key_id      TEXT UNIQUE NOT NULL,
        api_key     TEXT UNIQUE NOT NULL,
        name        TEXT NOT NULL DEFAULT '',
        models      TEXT NOT NULL DEFAULT '[]',   -- JSON list of allowed model names, empty=all
        rpm_limit   INTEGER NOT NULL DEFAULT 0,    -- 0 = unlimited
        tpm_limit   INTEGER NOT NULL DEFAULT 0,
        enabled     INTEGER NOT NULL DEFAULT 1,
        created_at  REAL NOT NULL,
        updated_at  REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS providers (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name  TEXT NOT NULL,                 -- client-facing name
        litellm_model TEXT NOT NULL,              -- e.g. openai/glm-5.2
        api_base    TEXT NOT NULL DEFAULT '',
        api_key     TEXT NOT NULL DEFAULT '',
        rpm         INTEGER NOT NULL DEFAULT 0,
        tpm         INTEGER NOT NULL DEFAULT 0,
        stream      INTEGER NOT NULL DEFAULT 0,
        extra_params TEXT NOT NULL DEFAULT '{}',   -- JSON dict
        enabled     INTEGER NOT NULL DEFAULT 1,
        sort_order  INTEGER NOT NULL DEFAULT 0,
        created_at  REAL NOT NULL,
        updated_at  REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS fallbacks (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        primary_model TEXT NOT NULL,
        fallback_model TEXT NOT NULL,
        sort_order  INTEGER NOT NULL DEFAULT 0,
        enabled     INTEGER NOT NULL DEFAULT 1
    );

    CREATE TABLE IF NOT EXISTS request_logs (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        ts          REAL NOT NULL,
        api_key_id  TEXT,
        model       TEXT,
        input_tokens INTEGER,
        output_tokens INTEGER,
        latency_ms  INTEGER,
        status      TEXT,
        error       TEXT
    );

    CREATE TABLE IF NOT EXISTS upstream_status (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        provider_id     INTEGER NOT NULL,
        model_name      TEXT NOT NULL,
        litellm_model   TEXT NOT NULL,
        status          TEXT NOT NULL DEFAULT 'unknown',
        last_error      TEXT NOT NULL DEFAULT '',
        last_error_code TEXT NOT NULL DEFAULT '',
        last_check_ts   REAL NOT NULL DEFAULT 0,
        last_ok_ts      REAL NOT NULL DEFAULT 0,
        last_error_ts   REAL NOT NULL DEFAULT 0,
        total_calls     INTEGER NOT NULL DEFAULT 0,
        ok_calls        INTEGER NOT NULL DEFAULT 0,
        error_calls     INTEGER NOT NULL DEFAULT 0,
        avg_latency_ms  REAL NOT NULL DEFAULT 0,
        updated_at      REAL NOT NULL DEFAULT 0,
        UNIQUE(provider_id)
    );

    CREATE TABLE IF NOT EXISTS virtual_models (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL UNIQUE,             -- 虚拟模型名（客户端看到的名字）
        strategy    TEXT NOT NULL DEFAULT 'round_robin', -- round_robin / random / weighted
        enabled     INTEGER NOT NULL DEFAULT 1,
        created_at  REAL NOT NULL,
        updated_at  REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS virtual_model_members (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        virtual_id  INTEGER NOT NULL REFERENCES virtual_models(id) ON DELETE CASCADE,
        provider_id INTEGER NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
        weight      INTEGER NOT NULL DEFAULT 1,
        sort_order  INTEGER NOT NULL DEFAULT 0,
        enabled     INTEGER NOT NULL DEFAULT 1,
        UNIQUE(virtual_id, provider_id)
    );

    CREATE TABLE IF NOT EXISTS resource_presets_litellm (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        litellm_model TEXT NOT NULL,
        created_at REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS resource_presets_api_base (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        api_base TEXT NOT NULL,
        created_at REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS resource_presets_api_key (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        api_key TEXT NOT NULL,
        created_at REAL NOT NULL
    );

    CREATE TABLE IF NOT EXISTS virtual_member_pauses (
        key TEXT PRIMARY KEY,
        pause_until REAL NOT NULL,
        consecutive_429s INTEGER NOT NULL DEFAULT 1,
        created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS provider_resources (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        name          TEXT NOT NULL,
        litellm_model TEXT NOT NULL DEFAULT '',
        api_base      TEXT NOT NULL DEFAULT '',
        api_key       TEXT NOT NULL DEFAULT '',
        created_at    REAL NOT NULL,
        updated_at    REAL NOT NULL
    );

    """)
    conn.commit()
    existing_cols = [c[1] for c in conn.execute("PRAGMA table_info('providers')").fetchall()]
    if "model_type" not in existing_cols:
        conn.execute("ALTER TABLE providers ADD COLUMN model_type INTEGER NOT NULL DEFAULT 0")
        conn.commit()

    # 迁移：provider_resources → 三类预设表
    migrate_provider_resources_to_presets()
    # 迁移：创建 virtual_member_pauses 表（如不存在）
    conn.execute("CREATE TABLE IF NOT EXISTS virtual_member_pauses (key TEXT PRIMARY KEY, pause_until REAL NOT NULL, consecutive_429s INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL)")
    conn.commit()


    # 迁移：为 fallbacks 表添加 enabled 列（1=启用, 0=禁用）
    existing_cols = [c[1] for c in conn.execute("PRAGMA table_info('fallbacks')").fetchall()]
    if "enabled" not in existing_cols:
        conn.execute("ALTER TABLE fallbacks ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1")
        conn.commit()
    conn.close()


# ── Provider Resources (LiteLLM 标识 + API Base + API Key 预设) ──

def create_provider_resource(name: str, litellm_model: str, api_base: str, api_key: str) -> dict:
    conn = get_conn()
    now = time.time()
    conn.execute(
        "INSERT INTO provider_resources (name, litellm_model, api_base, api_key, created_at, updated_at) VALUES (?,?,?,?,?,?)",
        (name, litellm_model, api_base, api_key, now, now)
    )
    conn.commit()
    rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    row = conn.execute("SELECT * FROM provider_resources WHERE id=?", (rid,)).fetchone()
    conn.close()
    return dict(row)

# ── Three-category Resource Presets CRUD ──

def create_resource_preset(category: str, name: str, value: str) -> dict:
    """创建资源预设。category: litellm | api_base | api_key"""
    conn = get_conn()
    now = time.time()
    if category == 'litellm':
        col, tbl = 'litellm_model', 'resource_presets_litellm'
    elif category == 'api_base':
        col, tbl = 'api_base', 'resource_presets_api_base'
    else:
        col, tbl = 'api_key', 'resource_presets_api_key'
    conn.execute(f"INSERT INTO {tbl} (name, {col}, created_at) VALUES (?,?,?)", (name, value, now))
    conn.commit()
    rid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    row = conn.execute(f"SELECT * FROM {tbl} WHERE id=?", (rid,)).fetchone()
    conn.close()
    return dict(row)

def list_resource_presets(category: str) -> list:
    """列出指定类别的资源预设"""
    conn = get_conn()
    tbl = {'litellm': 'resource_presets_litellm',
           'api_base': 'resource_presets_api_base',
           'api_key': 'resource_presets_api_key'}[category]
    rows = conn.execute(f"SELECT * FROM {tbl} ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_resource_preset(category: str, rid: int) -> dict | None:
    """获取指定类别的单个资源预设"""
    conn = get_conn()
    tbl = {'litellm': 'resource_presets_litellm',
           'api_base': 'resource_presets_api_base',
           'api_key': 'resource_presets_api_key'}[category]
    row = conn.execute(f"SELECT * FROM {tbl} WHERE id=?", (rid,)).fetchone()
    conn.close()
    return dict(row) if row else None

def update_resource_preset(category: str, rid: int, name: str = None, value: str = None) -> dict | None:
    """更新指定类别的资源预设"""
    conn = get_conn()
    tbl = {'litellm': 'resource_presets_litellm',
           'api_base': 'resource_presets_api_base',
           'api_key': 'resource_presets_api_key'}[category]
    row = conn.execute(f"SELECT * FROM {tbl} WHERE id=?", (rid,)).fetchone()
    if not row:
        conn.close()
        return None
    d = dict(row)
    new_name = name if name is not None else d.get('name')
    new_val = value if value is not None else d.get('litellm_model') or d.get('api_base') or d.get('api_key')
    col = {'litellm': 'litellm_model', 'api_base': 'api_base', 'api_key': 'api_key'}[category]
    conn.execute(f"UPDATE {tbl} SET name=?, {col}=? WHERE id=?", (new_name, new_val, rid))
    conn.commit()
    row = conn.execute(f"SELECT * FROM {tbl} WHERE id=?", (rid,)).fetchone()
    conn.close()
    return dict(row)

def delete_resource_preset(category: str, rid: int) -> bool:
    """删除指定类别的资源预设"""
    conn = get_conn()
    tbl = {'litellm': 'resource_presets_litellm',
           'api_base': 'resource_presets_api_base',
           'api_key': 'resource_presets_api_key'}[category]
    cur = conn.execute(f"DELETE FROM {tbl} WHERE id=?", (rid,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted

def migrate_provider_resources_to_presets():
    """把旧 provider_resources 表的数据迁移到三个新表（幂等）"""
    conn = get_conn()
    try:
        rows = conn.execute("SELECT * FROM provider_resources").fetchall()
    except Exception:
        conn.close()
        return
    for r in rows:
        name = r['name']
        lm = (r['litellm_model'] or '').strip()
        ab = (r['api_base'] or '').strip()
        ak = (r['api_key'] or '').strip()
        if lm:
            if not conn.execute("SELECT 1 FROM resource_presets_litellm WHERE name=? AND litellm_model=?", (name, lm)).fetchone():
                conn.execute("INSERT INTO resource_presets_litellm (name, litellm_model, created_at) VALUES (?,?,?)", (name, lm, r['created_at']))
        if ab:
            if not conn.execute("SELECT 1 FROM resource_presets_api_base WHERE name=? AND api_base=?", (name, ab)).fetchone():
                conn.execute("INSERT INTO resource_presets_api_base (name, api_base, created_at) VALUES (?,?,?)", (name, ab, r['created_at']))
        if ak:
            if not conn.execute("SELECT 1 FROM resource_presets_api_key WHERE name=? AND api_key=?", (name, ak)).fetchone():
                conn.execute("INSERT INTO resource_presets_api_key (name, api_key, created_at) VALUES (?,?,?)", (name, ak, r['created_at']))
    conn.commit()
    conn.close()


# ── Virtual Member Pause Management ──

def pause_virtual_member(vid: int, pid: int, duration: int) -> int:
    """暂停虚拟模型成员。duration=暂停秒数。返回累计 429 次数。"""
    conn = get_conn()
    key = f"{vid}:{pid}"
    now = time.time()
    row = conn.execute("SELECT consecutive_429s FROM virtual_member_pauses WHERE key=?", (key,)).fetchone()
    new_429s = (row['consecutive_429s'] + 1) if row else 1
    pause_until = now + duration
    conn.execute(
        "INSERT OR REPLACE INTO virtual_member_pauses (key, pause_until, consecutive_429s, created_at) VALUES (?,?,?,?)",
        (key, pause_until, new_429s, now)
    )
    conn.commit()
    conn.close()
    return new_429s

def get_active_pauses() -> dict:
    """获取所有未过期的暂停记录: {key: {pause_until, consecutive_429s}}"""
    conn = get_conn()
    now = time.time()
    # 3 分钟后自动恢复：顺手清掉所有已过期记录，避免 Router 重建时把过期成员继续跳过
    conn.execute("DELETE FROM virtual_member_pauses WHERE pause_until <= ?", (now,))
    conn.commit()
    rows = conn.execute("SELECT * FROM virtual_member_pauses WHERE pause_until > ?", (now,)).fetchall()
    conn.close()
    return {r['key']: {"pause_until": r['pause_until'], "consecutive_429s": r['consecutive_429s']} for r in rows}

def clear_member_pause(vid: int, pid: int):
    """清除暂停状态（成员恢复调用时）"""
    conn = get_conn()
    key = f"{vid}:{pid}"
    conn.execute("DELETE FROM virtual_member_pauses WHERE key=?", (key,))
    conn.commit()
    conn.close()

def is_member_paused(vid: int, pid: int) -> bool:
    """检查虚拟模型成员是否正在暂停中"""
    conn = get_conn()
    key = f"{vid}:{pid}"
    now = time.time()
    row = conn.execute("SELECT 1 FROM virtual_member_pauses WHERE key=? AND pause_until > ?", (key, now)).fetchone()
    conn.close()
    return row is not None

def any_pauses_expired(since_ts: float) -> bool:
    """检查是否有在 since_ts 之后到期的暂停记录（用于 Router 自动重建）"""
    conn = get_conn()
    row = conn.execute("SELECT 1 FROM virtual_member_pauses WHERE pause_until <= ? AND pause_until > 0 LIMIT 1", (since_ts,)).fetchone()
    conn.close()
    return row is not None

def list_provider_resources() -> list:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM provider_resources ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_provider_resource(rid: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM provider_resources WHERE id=?", (rid,)).fetchone()
    conn.close()
    return dict(row) if row else None

def update_provider_resource(rid: int, name: str = None, litellm_model: str = None,
                              api_base: str = None, api_key: str = None) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM provider_resources WHERE id=?", (rid,)).fetchone()
    if not row:
        conn.close()
        return None
    now = time.time()
    new_name = name if name is not None else row["name"]
    new_litellm = litellm_model if litellm_model is not None else row["litellm_model"]
    new_base = api_base if api_base is not None else row["api_base"]
    new_key = api_key if api_key is not None else row["api_key"]
    conn.execute(
        "UPDATE provider_resources SET name=?, litellm_model=?, api_base=?, api_key=?, updated_at=? WHERE id=?",
        (new_name, new_litellm, new_base, new_key, now, rid)
    )
    conn.commit()
    row = conn.execute("SELECT * FROM provider_resources WHERE id=?", (rid,)).fetchone()
    conn.close()
    return dict(row)

def delete_provider_resource(rid: int) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM provider_resources WHERE id=?", (rid,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


# ── Settings (key-value) ──

def get_setting(key: str, default: str = '') -> str:
    """读取配置项"""
    conn = get_conn()
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default

def set_setting(key: str, value: str):
    """写入配置项（不存在则插入，存在则更新）"""
    conn = get_conn()
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, str(value))
    )
    conn.commit()
    conn.close()


# ── Virtual Models ──

def create_virtual_model(name: str, strategy: str = 'round_robin') -> dict:
    conn = get_conn()
    now = time.time()
    conn.execute(
        "INSERT INTO virtual_models (name, strategy, enabled, created_at, updated_at) VALUES (?,?,1,?,?)",
        (name, strategy, now, now)
    )
    conn.commit()
    vid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    row = conn.execute("SELECT * FROM virtual_models WHERE id=?", (vid,)).fetchone()
    conn.close()
    return dict(row)

def list_virtual_models() -> list:
    """返回所有虚拟模型，含成员列表"""
    conn = get_conn()
    vms = conn.execute("SELECT * FROM virtual_models ORDER BY created_at DESC").fetchall()
    result = []
    for vm in vms:
        d = dict(vm)
        members = conn.execute(
            """SELECT m.*, p.model_name AS provider_name, p.litellm_model, p.enabled AS provider_enabled
               FROM virtual_model_members m
               JOIN providers p ON m.provider_id = p.id
               WHERE m.virtual_id=? ORDER BY m.sort_order""",
            (vm['id'],)
        ).fetchall()
        d['members'] = [dict(m) for m in members]
        result.append(d)
    conn.close()
    return result

def get_virtual_model_by_id(vid: int) -> dict | None:
    """按 id 查找虚拟模型，含成员。失败回调只有 pid/vid，必须用此函数。"""
    conn = get_conn()
    vm = conn.execute("SELECT * FROM virtual_models WHERE id=?", (vid,)).fetchone()
    if not vm:
        conn.close()
        return None
    d = dict(vm)
    members = conn.execute(
        """SELECT m.*, p.model_name AS provider_name, p.litellm_model, p.enabled AS provider_enabled
           FROM virtual_model_members m
           JOIN providers p ON m.provider_id = p.id
           WHERE m.virtual_id=? AND m.enabled=1 ORDER BY m.sort_order""",
        (d['id'],)
    ).fetchall()
    d['members'] = [dict(m) for m in members]
    conn.close()
    return d

def get_virtual_model(name: str) -> dict | None:
    """按名称查找虚拟模型，含成员"""
    conn = get_conn()
    vm = conn.execute("SELECT * FROM virtual_models WHERE name=?", (name,)).fetchone()
    if not vm:
        conn.close()
        return None
    d = dict(vm)
    members = conn.execute(
        """SELECT m.*, p.model_name AS provider_name, p.litellm_model, p.enabled AS provider_enabled
           FROM virtual_model_members m
           JOIN providers p ON m.provider_id = p.id
           WHERE m.virtual_id=? AND m.enabled=1 ORDER BY m.sort_order""",
        (d['id'],)
    ).fetchall()
    d['members'] = [dict(m) for m in members]
    conn.close()
    return d

def update_virtual_model(vid: int, **kwargs) -> dict:
    conn = get_conn()
    row = conn.execute("SELECT * FROM virtual_models WHERE id=?", (vid,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Virtual model not found")
    fields = []
    values = []
    for k, v in kwargs.items():
        if k in ("name", "strategy", "enabled"):
            if k == "enabled":
                v = 1 if v else 0
            fields.append(f"{k}=?")
            values.append(v)
    if not fields:
        conn.close()
        return dict(row)
    fields.append("updated_at=?")
    values.append(time.time())
    values.append(vid)
    conn.execute(f"UPDATE virtual_models SET {', '.join(fields)} WHERE id=?", values)
    conn.commit()
    row = conn.execute("SELECT * FROM virtual_models WHERE id=?", (vid,)).fetchone()
    conn.close()
    return dict(row)

def delete_virtual_model(vid: int) -> bool:
    conn = get_conn()
    conn.execute("DELETE FROM virtual_model_members WHERE virtual_id=?", (vid,))
    cur = conn.execute("DELETE FROM virtual_models WHERE id=?", (vid,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0

def set_virtual_model_members(vid: int, members: list):
    """设置虚拟模型的成员列表（全量覆盖）
    members: [{provider_id, weight, sort_order, enabled}, ...]
    注意：member enabled 始终与 provider enabled 保持一致，忽略传入的 enabled 值。
    """
    conn = get_conn()
    conn.execute("DELETE FROM virtual_model_members WHERE virtual_id=?", (vid,))
    for i, m in enumerate(members):
        # 查询 provider 的 enabled 状态
        p_row = conn.execute("SELECT enabled FROM providers WHERE id=?", (m['provider_id'],)).fetchone()
        member_enabled = 1 if (p_row and p_row["enabled"]) else 0
        conn.execute(
            "INSERT INTO virtual_model_members (virtual_id, provider_id, weight, sort_order, enabled) VALUES (?,?,?,?,?)",
            (vid, m['provider_id'], m.get('weight', 1), m.get('sort_order', i), member_enabled)
        )
    conn.commit()
    conn.close()


def sync_member_enabled_with_provider(pid: int, provider_enabled: bool):
    """同步虚拟模型成员的 enabled 状态，使其与上游 provider 保持一致。"""
    conn = get_conn()
    conn.execute(
        "UPDATE virtual_model_members SET enabled=? WHERE provider_id=?",
        (1 if provider_enabled else 0, pid)
    )
    conn.commit()
    conn.close()

def list_virtual_model_members(vid: int) -> list:
    conn = get_conn()
    rows = conn.execute(
        """SELECT m.*, p.model_name AS provider_name, p.litellm_model, p.enabled AS provider_enabled
           FROM virtual_model_members m
           JOIN providers p ON m.provider_id = p.id
           WHERE m.virtual_id=? ORDER BY m.sort_order""",
        (vid,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def rotate_virtual_member_to_end(vid: int, provider_id: int) -> bool:
    """将指定虚拟模型成员的 sort_order 设为最大值+1，移至队列末尾。
    返回是否成功旋转。
    """
    conn = get_conn()
    # 获取当前最大 sort_order
    row = conn.execute(
        "SELECT MAX(sort_order) as max_so FROM virtual_model_members WHERE virtual_id=?", (vid,)
    ).fetchone()
    max_so = row["max_so"] if row and row["max_so"] is not None else 0
    new_so = max_so + 1
    cur = conn.execute(
        "UPDATE virtual_model_members SET sort_order=? WHERE virtual_id=? AND provider_id=?", (new_so, vid, provider_id)
    )
    conn.commit()
    ok = cur.rowcount > 0
    conn.close()
    return ok


# ── API Keys ──

def create_api_key(name: str, models: list = None, rpm_limit: int = 0, tpm_limit: int = 0) -> dict:
    conn = get_conn()
    now = time.time()
    key_id = "key_" + secrets.token_hex(8)
    api_key = "sk-gw-" + secrets.token_hex(24)
    conn.execute(
        "INSERT INTO api_keys (key_id, api_key, name, models, rpm_limit, tpm_limit, enabled, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,1,?,?)",
        (key_id, api_key, name, json.dumps(models or []), rpm_limit, tpm_limit, now, now)
    )
    conn.commit()
    row = conn.execute("SELECT * FROM api_keys WHERE key_id=?", (key_id,)).fetchone()
    conn.close()
    return dict(row)


def list_api_keys() -> list:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM api_keys ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_api_key(key_id: str, **kwargs) -> dict:
    conn = get_conn()
    row = conn.execute("SELECT * FROM api_keys WHERE key_id=?", (key_id,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("API key not found")
    fields = []
    values = []
    for k, v in kwargs.items():
        if k in ("name", "models", "rpm_limit", "tpm_limit", "enabled"):
            if k == "models":
                v = json.dumps(v) if isinstance(v, list) else v
            fields.append(f"{k}=?")
            values.append(v)
    if not fields:
        conn.close()
        return dict(row)
    fields.append("updated_at=?")
    values.append(time.time())
    values.append(key_id)
    conn.execute(f"UPDATE api_keys SET {', '.join(fields)} WHERE key_id=?", values)
    conn.commit()
    row = conn.execute("SELECT * FROM api_keys WHERE key_id=?", (key_id,)).fetchone()
    conn.close()
    return dict(row)


def delete_api_key(key_id: str) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM api_keys WHERE key_id=?", (key_id,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def validate_api_key(api_key: str) -> dict | None:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM api_keys WHERE api_key=? AND enabled=1", (api_key,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


# ── Providers (model configs) ──

def create_provider(data: dict) -> dict:
    conn = get_conn()
    now = time.time()
    conn.execute(
        "INSERT INTO providers (model_name, litellm_model, api_base, api_key, rpm, tpm, stream, extra_params, rpm_auto, timeout, model_type, enabled, sort_order, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            data["model_name"],
            data["litellm_model"],
            data.get("api_base", ""),
            data.get("api_key", ""),
            data.get("rpm", 0),
            data.get("tpm", 0),
            1 if data.get("stream") else 0,
            json.dumps(data.get("extra_params", {})),
            1 if data.get("rpm_auto") else 0,
            data.get("timeout", 20),
            1 if data.get("model_type") else 0,
            1 if data.get("enabled", True) else 0,
            data.get("sort_order", 0),
            now, now
        )
    )
    conn.commit()
    pid = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    row = conn.execute("SELECT * FROM providers WHERE id=?", (pid,)).fetchone()
    conn.close()
    return dict(row)


def list_providers() -> list:
    conn = get_conn()
    rows = conn.execute("""
        SELECT p.*,
               at.current_rpm AS effective_rpm,
               at.current_tpm AS effective_tpm,
               at.success_counter AS auto_success_counter
        FROM providers p
        LEFT JOIN auto_tune at ON at.provider_id = p.id
        ORDER BY p.sort_order, p.created_at
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_provider(pid: int) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM providers WHERE id=?", (pid,)).fetchone()
    conn.close()
    if not row:
        return None
    return dict(row)


def update_provider(pid: int, **kwargs) -> dict:
    conn = get_conn()
    row = conn.execute("SELECT * FROM providers WHERE id=?", (pid,)).fetchone()
    if not row:
        conn.close()
        raise ValueError("Provider not found")
    fields = []
    values = []
    for k, v in kwargs.items():
        if k in ("model_name", "litellm_model", "api_base", "api_key", "rpm", "tpm", "stream", "extra_params", "rpm_auto", "timeout", "model_type", "enabled", "sort_order"):
            if k == "extra_params" and isinstance(v, dict):
                v = json.dumps(v)
            if k in ("stream", "enabled", "rpm_auto"):
                v = 1 if v else 0
            fields.append(f"{k}=?")
            values.append(v)
    if not fields:
        conn.close()
        return dict(row)
    fields.append("updated_at=?")
    values.append(time.time())
    values.append(pid)
    conn.execute(f"UPDATE providers SET {', '.join(fields)} WHERE id=?", values)
    conn.commit()
    row = conn.execute("SELECT * FROM providers WHERE id=?", (pid,)).fetchone()
    conn.close()
    return dict(row)


def delete_provider(pid: int) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM providers WHERE id=?", (pid,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


# ── Fallbacks ──

def list_fallbacks() -> list:
    """返回全部 fallback 规则（含 enabled 状态），用于前端展示。"""
    conn = get_conn()
    rows = conn.execute("SELECT * FROM fallbacks ORDER BY sort_order").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def list_enabled_fallbacks() -> list:
    """只返回 enabled=1 的 fallback 规则，用于构建 litellm Router。"""
    conn = get_conn()
    rows = conn.execute("SELECT * FROM fallbacks WHERE enabled=1 ORDER BY sort_order").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def set_fallback(primary: str, fallbacks: list):
    conn = get_conn()
    conn.execute("DELETE FROM fallbacks WHERE primary_model=?", (primary,))
    for i, fb in enumerate(fallbacks):
        conn.execute(
            "INSERT INTO fallbacks (primary_model, fallback_model, sort_order, enabled) VALUES (?,?,?,1)",
            (primary, fb, i)
        )
    conn.commit()
    conn.close()


def toggle_fallback(row_id: int, enabled: bool):
    """启用/禁用单条 fallback 规则。"""
    conn = get_conn()
    conn.execute("UPDATE fallbacks SET enabled=? WHERE id=?", (1 if enabled else 0, row_id))
    conn.commit()
    conn.close()


def delete_fallback(primary: str):
    conn = get_conn()
    conn.execute("DELETE FROM fallbacks WHERE primary_model=?", (primary,))
    conn.commit()
    conn.close()


# ── Logs ──

def add_log(entry: dict):
    conn = get_conn()
    conn.execute(
        "INSERT INTO request_logs (ts, api_key_id, model, input_tokens, output_tokens, latency_ms, status, error, routing) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (
            entry.get("ts", time.time()),
            entry.get("api_key_id", ""),
            entry.get("model", ""),
            entry.get("input_tokens", 0),
            entry.get("output_tokens", 0),
            entry.get("latency_ms", 0),
            entry.get("status", ""),
            entry.get("error", ""),
            entry.get("routing", "")
        )
    )
    conn.commit()
    conn.close()


def list_logs(limit=100) -> list:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM request_logs ORDER BY ts DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def clear_logs():
    conn = get_conn()
    conn.execute("DELETE FROM request_logs")
    conn.execute("DELETE FROM sqlite_sequence WHERE name='request_logs'")
    conn.commit()
    conn.close()


# ── Stats ──

def get_stats_summary() -> dict:
    """全局汇总"""
    conn = get_conn()
    row = conn.execute("""
        SELECT
            COUNT(*) as total_calls,
            COALESCE(SUM(input_tokens), 0) as total_input,
            COALESCE(SUM(output_tokens), 0) as total_output,
            COALESCE(AVG(latency_ms), 0) as avg_latency,
            COALESCE(SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END), 0) as ok_count,
            COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END), 0) as error_count
        FROM request_logs
    """).fetchone()
    conn.close()
    r = dict(row)
    r["total_tokens"] = r["total_input"] + r["total_output"]
    r["success_rate"] = round(r["ok_count"] / r["total_calls"] * 100, 1) if r["total_calls"] > 0 else 0
    return r


def get_stats_by_key() -> list:
    """按 API Key 统计"""
    conn = get_conn()
    rows = conn.execute("""
        SELECT
            k.name as key_name,
            k.api_key,
            k.key_id,
            COUNT(l.id) as call_count,
            COALESCE(SUM(l.input_tokens), 0) as input_tokens,
            COALESCE(SUM(l.output_tokens), 0) as output_tokens,
            COALESCE(AVG(l.latency_ms), 0) as avg_latency,
            COALESCE(SUM(l.latency_ms), 0) as total_latency,
            COALESCE(SUM(CASE WHEN l.status='ok' THEN 1 ELSE 0 END), 0) as ok_count,
            COALESCE(SUM(CASE WHEN l.status='error' THEN 1 ELSE 0 END), 0) as error_count,
            MAX(l.ts) as last_call
        FROM api_keys k
        LEFT JOIN request_logs l ON k.key_id = l.api_key_id
        GROUP BY k.key_id
        ORDER BY call_count DESC
    """).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["total_tokens"] = d["input_tokens"] + d["output_tokens"]
        d["avg_latency"] = round(d["avg_latency"], 1)
        result.append(d)
    return result


def get_stats_hourly(hours: int = 24) -> list:
    """按小时聚合"""
    conn = get_conn()
    now = time.time()
    start = now - hours * 3600
    rows = conn.execute("""
        SELECT
            CAST((ts - ?) / 3600 AS INTEGER) as hour_bucket,
            COUNT(*) as call_count,
            COALESCE(SUM(input_tokens), 0) as input_tokens,
            COALESCE(SUM(output_tokens), 0) as output_tokens,
            COALESCE(AVG(latency_ms), 0) as avg_latency
        FROM request_logs
        WHERE ts >= ?
        GROUP BY hour_bucket
        ORDER BY hour_bucket
    """, (start, start)).fetchall()
    conn.close()
    result = []
    existing = {r["hour_bucket"]: dict(r) for r in rows}
    for i in range(max(hours, len(rows))):
        if i in existing:
            d = existing[i]
            d["avg_latency"] = round(d["avg_latency"], 1)
        else:
            d = {"hour_bucket": i, "call_count": 0, "input_tokens": 0, "output_tokens": 0, "avg_latency": 0}
        result.append(d)
    return result


def get_stats_by_model() -> list:
    """按请求模型统计"""
    conn = get_conn()
    rows = conn.execute("""
        SELECT
            model,
            COUNT(*) as call_count,
            COALESCE(SUM(input_tokens), 0) as input_tokens,
            COALESCE(SUM(output_tokens), 0) as output_tokens,
            COALESCE(AVG(latency_ms), 0) as avg_latency
        FROM request_logs
        WHERE model IS NOT NULL AND model != ''
        GROUP BY model
        ORDER BY call_count DESC
        LIMIT 20
    """).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["total_tokens"] = d["input_tokens"] + d["output_tokens"]
        d["avg_latency"] = round(d["avg_latency"], 1)
        result.append(d)
    return result


def get_stats_by_actual_model() -> list:
    """按实际路由模型统计（从 routing 字段提取）"""
    conn = get_conn()
    rows = conn.execute("""
        SELECT
            CASE
                WHEN routing IS NOT NULL AND routing != ''
                THEN COALESCE(json_extract(routing, '$.response_model'), model)
                ELSE model
            END as actual_model,
            COUNT(*) as call_count,
            COALESCE(SUM(input_tokens), 0) as input_tokens,
            COALESCE(SUM(output_tokens), 0) as output_tokens,
            COALESCE(AVG(latency_ms), 0) as avg_latency
        FROM request_logs
        WHERE model IS NOT NULL AND model != ''
        GROUP BY actual_model
        ORDER BY call_count DESC
        LIMIT 20
    """).fetchall()
    conn.close()
    result = []
    for r in rows:
        d = dict(r)
        d["model"] = d.pop("actual_model", "")
        d["total_tokens"] = d["input_tokens"] + d["output_tokens"]
        d["avg_latency"] = round(d["avg_latency"], 1)
        result.append(d)
    return result


# ── Upstream Status ──

def init_upstream_status(provider_id: int, model_name: str, litellm_model: str):
    """初始化上游状态记录"""
    conn = get_conn()
    now = time.time()
    conn.execute(
        """INSERT OR IGNORE INTO upstream_status
           (provider_id, model_name, litellm_model, status, last_check_ts, updated_at)
           VALUES (?,?,?,?,?,?)""",
        (provider_id, model_name, litellm_model, 'unknown', now, now)
    )
    conn.commit()
    conn.close()


def update_upstream_status(provider_id: int, status: str, error: str = '', error_code: str = '', latency_ms: int = 0):
    """更新上游状态，根据错误码自动分类状态"""
    conn = get_conn()
    now = time.time()
    
    # 根据错误码推断状态
    if not status and error_code:
        ec = str(error_code)
        if ec in ('429', 'rate_limit'):
            if 'rpm' in error.lower() or 'request' in error.lower():
                status = 'rpm_busy'
            else:
                status = 'rpm_busy'
        elif ec in ('500', '502', '503'):
            status = 'error'
        elif ec in ('401', '403'):
            status = 'invalid'
        elif ec == '408' or 'timeout' in error.lower():
            status = 'timeout'
        elif 'disabled' in error.lower() or 'quota' in error.lower():
            status = 'error'
        else:
            status = 'error'
    
    if not status:
        status = 'unknown'
    
    row = conn.execute(
        "SELECT * FROM upstream_status WHERE provider_id=?", (provider_id,)
    ).fetchone()
    
    if row:
        r = dict(row)
        total = r['total_calls'] + 1
        ok_calls = r['ok_calls'] + (1 if status == 'ok' else 0)
        error_calls = r['error_calls'] + (0 if status == 'ok' else 1)
        old_avg = r['avg_latency_ms']
        new_avg = (old_avg * r['total_calls'] + latency_ms) / total if total > 0 else latency_ms
        
        last_ok_ts = r['last_ok_ts']
        last_error_ts = r['last_error_ts']
        if status == 'ok':
            last_ok_ts = now
        else:
            last_error_ts = now
        
        # Keep model_name / litellm_model current by syncing from providers table
        prow = conn.execute("SELECT model_name, litellm_model FROM providers WHERE id=?", (provider_id,)).fetchone()
        _mn = prow["model_name"] if prow else r.get("model_name", "")
        _lm = prow["litellm_model"] if prow else r.get("litellm_model", "")
        
        conn.execute(
            """UPDATE upstream_status SET
               status=?, last_error=?, last_error_code=?, last_check_ts=?,
               last_ok_ts=?, last_error_ts=?, total_calls=?, ok_calls=?,
               error_calls=?, avg_latency_ms=?, updated_at=?,
               model_name=?, litellm_model=?
               WHERE provider_id=?""",
            (status, error[:500] if error else '', error_code, now,
             last_ok_ts, last_error_ts, total, ok_calls,
             error_calls, round(new_avg, 1), now, _mn, _lm, provider_id)
        )
    else:
        # 插入时从 providers 表获取真实名称，而非空字符串
        prow = conn.execute("SELECT model_name, litellm_model FROM providers WHERE id=?", (provider_id,)).fetchone()
        _mn = prow["model_name"] if prow else ""
        _lm = prow["litellm_model"] if prow else ""
        conn.execute(
            """INSERT INTO upstream_status
               (provider_id, model_name, litellm_model, status, last_error, last_error_code,
                last_check_ts, last_ok_ts, last_error_ts, total_calls, ok_calls, error_calls,
                avg_latency_ms, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,1,?,?,?,?)""",
            (provider_id, _mn, _lm, status, error[:500] if error else '', error_code,
             now, now if status == 'ok' else 0, now if status != 'ok' else 0,
             1 if status == 'ok' else 0, 1 if status != 'ok' else 0,
             latency_ms, now)
        )
    
    conn.commit()
    conn.close()


def refresh_upstream_status_label(provider_id: int, status: str, error: str = '', error_code: str = '', latency_ms: int = 0):
    """手动测试专用：仅刷新状态标签和时间戳，不累加调用计数（total/ok/error/avg 保持不变）。
    让“测试结果”与状态灯对齐，避免 rpm_busy 等旧状态长期停留在无流量的上游上。
    若无记录则不创建（真实业务流量到达时 init/update 会建）。"""
    conn = get_conn()
    now = time.time()
    row = conn.execute("SELECT * FROM upstream_status WHERE provider_id=?", (provider_id,)).fetchone()
    if not row:
        conn.close()
        return
    last_ok_ts = row['last_ok_ts']
    last_error_ts = row['last_error_ts']
    if status == 'ok':
        last_ok_ts = now
    else:
        last_error_ts = now
    prow = conn.execute("SELECT model_name, litellm_model FROM providers WHERE id=?", (provider_id,)).fetchone()
    _mn = prow["model_name"] if prow else row.get("model_name", "")
    _lm = prow["litellm_model"] if prow else row.get("litellm_model", "")
    conn.execute(
        """UPDATE upstream_status SET
           status=?, last_error=?, last_error_code=?, last_check_ts=?,
           last_ok_ts=?, last_error_ts=?, updated_at=?,
           model_name=?, litellm_model=?
           WHERE provider_id=?""",
        (status, error[:500] if error else '', error_code, now,
         last_ok_ts, last_error_ts, now, _mn, _lm, provider_id)
    )
    conn.commit()
    conn.close()


def list_upstream_status() -> list:
    """获取所有上游状态（含当前调优 RPM）"""
    conn = get_conn()
    rows = conn.execute(
        """SELECT u.id, u.provider_id, p.model_type,
                  COALESCE(p.model_name, u.model_name) AS model_name,
                  COALESCE(p.litellm_model, u.litellm_model) AS litellm_model,
                  u.status, u.last_error, u.last_error_code,
                  u.last_check_ts, u.last_ok_ts, u.last_error_ts,
                  u.total_calls, u.ok_calls, u.error_calls, u.avg_latency_ms,
                  u.updated_at,
                  a.rpm_auto, a.current_rpm, a.original_rpm, a.success_counter
           FROM upstream_status u
           JOIN providers p ON u.provider_id = p.id
           LEFT JOIN auto_tune a ON a.provider_id = u.provider_id
           ORDER BY p.sort_order, p.created_at"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_upstream_summary() -> dict:
    """获取上游状态汇总"""
    conn = get_conn()
    rows = conn.execute("""SELECT u.status, COUNT(*) as cnt
                         FROM upstream_status u
                         JOIN providers p ON u.provider_id = p.id
                         GROUP BY u.status""").fetchall()
    conn.close()
    counts = {'ok': 0, 'error': 0, 'rpm_busy': 0, 'tpm_exceeded': 0, 'invalid': 0, 'timeout': 0, 'unknown': 0}
    for r in rows:
        s = r['status']
        if s in counts:
            counts[s] = r['cnt']
        else:
            counts['unknown'] += r['cnt']
    return counts
