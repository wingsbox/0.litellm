"""Auto-tune RPM/TPM based on upstream response status.

算法：
- 收到 429/RPM 错误 → 下调该 provider 的 rpm 30%（保留最小值，0 不受影响）
- 收到 429/TPM 错误 → 下调该 provider 的 tpm 30%
- 连续成功 N 次（可配）→ 上调 15%（回到用户原始值为止，可设上限）
- 原始值 = 首次设置时的 rpm/tpm，存于 auto_tune 表
- 0 = 不限流，不参与调整
"""
import sqlite3
import time
import threading
import json
from pathlib import Path

# PyInstaller compatibility: DB goes next to the EXE (writable location)
import sys as _sys
if getattr(_sys, 'frozen', False):
    DB_PATH = str(Path(_sys.executable).parent / "gateway.db")
else:
    DB_PATH = str(Path(__file__).parent / "gateway.db")
_lock = threading.Lock()

# 可调参数
DOWNGRADE_RATE = 0.7      # 失败下调 30%
UPGRADE_RATE = 1.15       # 成功上调 15%
SUCCESS_THRESHOLD = 5      # 连续成功次数触发上调
MIN_RPM = 1
MIN_TPM = 100
AUTO_INITIAL_RPM = 50      # RPM=0（不限制）首次限流后初始值


def _get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _ensure_table():
    """创建 auto_tune 表（如果不存在）"""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS auto_tune (
            provider_id INTEGER PRIMARY KEY,
            model_name TEXT NOT NULL,
            original_rpm INTEGER NOT NULL DEFAULT 0,
            original_tpm INTEGER NOT NULL DEFAULT 0,
            original_rpm_locked INTEGER NOT NULL DEFAULT 0,
            original_tpm_locked INTEGER NOT NULL DEFAULT 0,
            current_rpm INTEGER NOT NULL DEFAULT 0,
            current_tpm INTEGER NOT NULL DEFAULT 0,
            last_downgrade_ts REAL NOT NULL DEFAULT 0,
            success_counter INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()


def init_auto_tune():
    _ensure_table()
    # migration: add missing columns
    conn = _get_conn()
    for col_sql in [
        "ALTER TABLE auto_tune ADD COLUMN rpm_auto INTEGER NOT NULL DEFAULT 0",
        "ALTER TABLE auto_tune ADD COLUMN last_upgrade_ts REAL NOT NULL DEFAULT 0",
        "ALTER TABLE auto_tune ADD COLUMN success_counter INTEGER NOT NULL DEFAULT 0",
    ]:
        try:
            conn.execute(col_sql)
        except sqlite3.OperationalError:
            pass
    conn.commit()
    conn.close()


def record_failure(provider_id: int, failure_type: str = "rpm", error_msg: str = ""):
    """
    记录一次限流失败。
    failure_type: 'rpm' | 'tpm' | 'unknown'
    """
    with _lock:
        conn = _get_conn()
        now = time.time()

        # 读取 provider 当前 rpm/tpm
        row = conn.execute("SELECT * FROM providers WHERE id=?", (provider_id,)).fetchone()
        # 仅对 rpm_auto=1 的 provider 执行自动调优
        if row and not row["rpm_auto"]:
            conn.close()
            return
        if not row:
            conn.close()
            return

        current_rpm = row["rpm"] or 0
        current_tpm = row["tpm"] or 0

        # 读取 auto_tune 记录
        at = conn.execute("SELECT * FROM auto_tune WHERE provider_id=?", (provider_id,)).fetchone()
        if not at:
            # 首次失败：记录原始值
            original_rpm = current_rpm
            original_tpm = current_tpm
            original_rpm_locked = 0
            original_tpm_locked = 0
        else:
            original_rpm = at["original_rpm"]
            original_tpm = at["original_tpm"]
            original_rpm_locked = at["original_rpm_locked"]
            original_tpm_locked = at["original_tpm_locked"]

        new_rpm = current_rpm
        new_tpm = current_tpm
        last_downgrade = at["last_downgrade_ts"] if at else 0

        if failure_type == "rpm":
            if current_rpm == 0:
                # 首次限流：从不限制降到初始值
                new_rpm = AUTO_INITIAL_RPM
                last_downgrade = now
            else:
                new_rpm = max(MIN_RPM, int(current_rpm * DOWNGRADE_RATE))
                if new_rpm == current_rpm:
                    new_rpm = current_rpm - 1
                    new_rpm = max(MIN_RPM, new_rpm)
                last_downgrade = now
        elif failure_type == "tpm":
            # 不管 TPM 还是 RPM 限流，只要 RPM=0（不限制）就先设初始值
            if current_rpm == 0:
                new_rpm = AUTO_INITIAL_RPM
                last_downgrade = now
            if current_tpm > 0:
                new_tpm = max(MIN_TPM, int(current_tpm * DOWNGRADE_RATE))
                if new_tpm == current_tpm:
                    new_tpm = current_tpm - MIN_TPM
                    new_tpm = max(MIN_TPM, new_tpm)
                last_downgrade = now

        # 更新 providers 表
        updates = []
        values = []
        if new_rpm != current_rpm:
            updates.append("rpm=?")
            values.append(new_rpm)
        if new_tpm != current_tpm:
            updates.append("tpm=?")
            values.append(new_tpm)
        if updates:
            values.append(now)
            values.append(provider_id)
            conn.execute(f"UPDATE providers SET {', '.join(updates)}, updated_at=? WHERE id=?", values)

        # 更新/创建 auto_tune 表
        if at:
            conn.execute("""
                UPDATE auto_tune SET
                    current_rpm=?, current_tpm=?,
                    last_downgrade_ts=?, success_counter=0, updated_at=?
                WHERE provider_id=?
            """, (new_rpm, new_tpm, last_downgrade, now, provider_id))
        else:
            conn.execute("""
                INSERT INTO auto_tune (provider_id, model_name, original_rpm, original_tpm,
                                       current_rpm, current_tpm, last_downgrade_ts,
                                       rpm_auto, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, (provider_id, row["model_name"], original_rpm, original_tpm,
                  new_rpm, new_tpm, last_downgrade, 1, now, now))

        conn.commit()
        conn.close()

        print(f"[AUTO-TUNE] pid={provider_id} {row['model_name']}: {failure_type} downgraded rpm={current_rpm}->{new_rpm} tpm={current_tpm}->{new_tpm}")


def record_success(provider_id: int):
    """
    记录一次成功调用。连续 SUCCESS_THRESHOLD 次后上调一次。
    使用 auto_tune 表的 last_downgrade_ts 来追踪：
    如果最后一次降级超过 30 秒且无新失败，视为恢复，上调一次。
    """
    with _lock:
        conn = _get_conn()
        now = time.time()

        # 检查 provider 是否启用自动调优
        prow = conn.execute("SELECT rpm_auto FROM providers WHERE id=?", (provider_id,)).fetchone()
        if not prow or not prow["rpm_auto"]:
            conn.close()
            return

        at = conn.execute("SELECT * FROM auto_tune WHERE provider_id=?", (provider_id,)).fetchone()
        if not at:
            conn.close()
            return  # 没有降级记录，无需上调

        if at["last_downgrade_ts"] == 0:
            conn.close()
            return

        # 连续成功计数器
        counter = (at["success_counter"] or 0) + 1
        if counter < SUCCESS_THRESHOLD:
            conn.execute("UPDATE auto_tune SET success_counter=?, updated_at=? WHERE provider_id=?",
                         (counter, now, provider_id))
            conn.commit()
            conn.close()
            return

        # 计数达到阈值，允许上调。重置计数器
        counter = 0

        current_rpm = at["current_rpm"]
        current_tpm = at["current_tpm"]
        original_rpm = at["original_rpm"]
        original_tpm = at["original_tpm"]

        new_rpm = current_rpm
        new_tpm = current_tpm

        if current_rpm > 0 and current_rpm < original_rpm:
            # int(1 * 1.15) = 1 → would never recover, so at least +1
            new_rpm = min(original_rpm, max(current_rpm + 1, int(current_rpm * UPGRADE_RATE)))
        elif original_rpm == 0 and current_rpm > 0:
            # original was 0 (unlimited): recovery means reset to 0
            new_rpm = 0
        if current_tpm > 0 and current_tpm < original_tpm:
            new_tpm = min(original_tpm, max(current_tpm + MIN_TPM, int(current_tpm * UPGRADE_RATE)))
        elif original_tpm == 0 and current_tpm > 0:
            new_tpm = 0

        if new_rpm != current_rpm or new_tpm != current_tpm:
            updates = []
            values = []
            if new_rpm != current_rpm:
                updates.append("rpm=?")
                values.append(new_rpm)
            if new_tpm != current_tpm:
                updates.append("tpm=?")
                values.append(new_tpm)
            values.append(now)
            values.append(provider_id)
            conn.execute(f"UPDATE providers SET {', '.join(updates)}, updated_at=? WHERE id=?", values)
            conn.execute("""
                UPDATE auto_tune SET
                    current_rpm=?, current_tpm=?, success_counter=0, last_upgrade_ts=?, updated_at=?
                WHERE provider_id=?
            """, (new_rpm, new_tpm, now, now, provider_id))
            conn.commit()
            print(f"[AUTO-TUNE] pid={provider_id} {at['model_name']}: upgraded rpm={current_rpm}->{new_rpm} tpm={current_tpm}->{new_tpm}")
        else:
            # 没有变化也要写入计数器
            conn.execute("UPDATE auto_tune SET success_counter=?, updated_at=? WHERE provider_id=?",
                         (counter, now, provider_id))
            conn.commit()

        conn.close()


def get_auto_tune_status(provider_id: int) -> dict | None:
    """获取自动调优状态"""
    conn = _get_conn()
    row = conn.execute("SELECT * FROM auto_tune WHERE provider_id=?", (provider_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_tune_state(model_name: str) -> dict | None:
    """获取指定模型的 auto_tune 推荐值"""
    conn = _get_conn()
    row = conn.execute("SELECT * FROM auto_tune WHERE model_name=?", (model_name,)).fetchone()
    conn.close()
    if row:
        return dict(row)
    return None


def get_all_auto_tune() -> list:
    """获取所有 provider 的自动调优状态"""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT at.*, p.rpm as actual_rpm, p.tpm as actual_tpm
        FROM auto_tune at
        LEFT JOIN providers p ON at.provider_id = p.id
        ORDER BY at.provider_id
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def reset_auto_tune(provider_id: int) -> bool:
    """手动重置该 provider 的 auto_tune 到原始值（保留 auto_tune 记录）"""
    with _lock:
        conn = _get_conn()
        at = conn.execute("SELECT * FROM auto_tune WHERE provider_id=?", (provider_id,)).fetchone()
        if not at:
            conn.close()
            return False
        conn.execute("UPDATE providers SET rpm=?, tpm=?, updated_at=? WHERE id=?",
                     (at["original_rpm"], at["original_tpm"], time.time(), provider_id))
        conn.execute("UPDATE auto_tune SET current_rpm=?, current_tpm=?, success_counter=0, updated_at=? WHERE provider_id=?",
                     (at["original_rpm"], at["original_tpm"], time.time(), provider_id))
        conn.commit()
        conn.close()
        return True


def clear_auto_tune(provider_id: int) -> bool:
    """清除该 provider 的 auto_tune 记录，恢复 providers 表原始值，关闭自动模式"""
    with _lock:
        conn = _get_conn()
        at = conn.execute("SELECT * FROM auto_tune WHERE provider_id=?", (provider_id,)).fetchone()
        if not at:
            conn.close()
            return False
        conn.execute("UPDATE providers SET rpm=?, rpm_auto=0, updated_at=? WHERE id=?",
                     (at["original_rpm"], time.time(), provider_id))
        conn.execute("DELETE FROM auto_tune WHERE provider_id=?", (provider_id,))
        conn.commit()
        conn.close()
        return True


def clear_all_auto_tune() -> int:
    """清除所有 auto_tune 记录，恢复 providers 原始值，关闭自动模式"""
    with _lock:
        conn = _get_conn()
        rows = conn.execute("SELECT * FROM auto_tune").fetchall()
        for at in rows:
            conn.execute("UPDATE providers SET rpm=?, rpm_auto=0, updated_at=? WHERE id=?",
                         (at["original_rpm"], time.time(), at["provider_id"]))
        conn.execute("DELETE FROM auto_tune")
        conn.commit()
        n = len(rows)
        conn.close()
        return n