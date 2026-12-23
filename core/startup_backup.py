# core/startup_backup.py
"""
啟動備份：把重要資料複製一份到專案外的備份資料夾。觸發點有兩種：
  - main.py 每次啟動：run_and_report()，備記憶檔與 BACKUP_CONFIG["items"] 全部。
  - 工具（chat_probe、eval_runner、judge_examples）：backup_items()，開跑時備 source、
    跑完備自己的 reports 那一項（報告不必等到下次啟動 AOFOS 才備到）。

為什麼要它
  原本所有備份（遷移前自動備份、tools/backup_memory.py 手動備份）都在 data/backups/，
  跟正式記憶檔同一個資料夾：專案資料夾被刪、搬錯、或 git clean -x（會連 .gitignore 擋的 data/ 一起刪）
  時正本與備份一起消失。記憶遺失不可回復（〈現況-開場〉基本準則）。

規則（2026-12-09 邪狼裁定）
  - 備份只寫不讀：AOFOS 不從備份資料夾取資料。例外是本模組自己的核對與比對（筆數、內容有沒有變）。
  - 不自動刪除任何東西：備份由邪狼手動清。所以每次啟動印一行備份資料夾總大小，提醒該清了。
  - 記憶檔（memory/）：每次啟動存一份，檔名帶日期時間；內容跟上一份一樣也照存。
    存完核對原句筆數；比上一份少就大聲警告（原句區不刪列，正常只增不減）。
  - 其餘（reports/、source/、memory/舊備份/）：內容沒變不重複存；變了一點就另存一份
    「檔名.v日期_時間.副檔名」，舊版留著。
  - 失敗：大聲警告，但照常啟動（備份失敗不會傷到現有資料；擋住啟動會讓她整個不能用）。

備份資料夾的位置與清單在 config.py 的 BACKUP_CONFIG（唯一來源）。
還原步驟寫在〈現況-程式結構〉。
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
from datetime import datetime

# 不備份：-shm 是 SQLite 的暫存索引，打開就會變，留著只會每次啟動多一個假版本。
_SKIP_SUFFIXES = ("-shm", ".pyc")
_SKIP_DIRS = {"__pycache__"}
_STAMP = "%Y%m%d_%H%M%S"


class Summary:
    def __init__(self) -> None:
        self.memory = ""          # 記憶檔備份結果（檔名或說明）
        self.added = 0            # 第一次備份的檔
        self.versioned = 0        # 內容變了、另存新版的檔
        self.warnings: list[str] = []

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


# ── 記憶檔 ───────────────────────────────────────────────────

def _count(path: str) -> int:
    # 唯讀＋immutable：不加鎖、不建 -shm／-wal，不動到備份（舊的 WAL 模式備份也一樣）
    cx = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        return cx.execute("SELECT COUNT(*) FROM transcript").fetchone()[0]
    finally:
        cx.close()


def _latest_memory_backup(d: str, stem: str) -> str | None:
    pat = re.compile(rf"^{re.escape(stem)}_\d{{8}}_\d{{6}}\.db$")
    names = sorted(n for n in os.listdir(d) if pat.match(n))   # 檔名帶時間，排序即時間序
    return os.path.join(d, names[-1]) if names else None


def backup_memory_db(src: str, root: str, s: Summary) -> None:
    from tools.backup_memory import backup   # 備份＋核對原句筆數的唯一實作

    if not os.path.isfile(src):
        s.memory = "記憶檔不存在，略過（第一次啟動會建）"
        return
    d = os.path.join(root, "memory")
    os.makedirs(d, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    prev = _latest_memory_backup(d, stem)   # 先找上一份，再存新的
    dst = backup(src, dst_dir=d)
    s.memory = os.path.basename(dst)
    if prev:
        n_prev, n_now = _count(prev), _count(dst)
        if n_now < n_prev:
            s.warn(f"原句筆數比上一份備份少（{os.path.basename(prev)}：{n_prev} → 這次 {n_now}）。"
                   f"記憶可能被清空或寫壞；舊備份都還在 {d}")


# ── 其餘檔案：內容有變才另存 ─────────────────────────────────

def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _latest_version(dst: str) -> str:
    """dst 本身或它最新的「.v日期_時間」版本。"""
    d, name = os.path.split(dst)
    stem, ext = os.path.splitext(name)
    pat = re.compile(rf"^{re.escape(stem)}\.v\d{{8}}_\d{{6}}{re.escape(ext)}$")
    vers = sorted(n for n in os.listdir(d) if pat.match(n))
    return os.path.join(d, vers[-1]) if vers else dst


def _same(src: str, old: str) -> bool:
    a, b = os.stat(src), os.stat(old)
    if a.st_size != b.st_size:
        return False
    if int(a.st_mtime) == int(b.st_mtime):   # copy2 會保留修改時間；兩者都一樣就不必算雜湊
        return True
    return _sha(src) == _sha(old)


def _copy_one(src: str, dst: str, s: Summary) -> None:
    wal = src + "-wal"
    if src.endswith(".db") and os.path.exists(wal) and os.path.getsize(wal) > 0:
        # 直接複製 .db 時，還在 -wal 裡的最後幾筆不在檔內；資料夾備份會連 -wal 一起複製，單檔備份不會。
        s.warn(f"{src} 的 -wal 不是空的，單獨這份 .db 可能少了最後幾筆")
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        s.added += 1
        return
    if _same(src, _latest_version(dst)):
        return
    stem, ext = os.path.splitext(dst)
    shutil.copy2(src, f"{stem}.v{datetime.now():{_STAMP}}{ext}")
    s.versioned += 1


def mirror(project_root: str, rel: str, dst_root: str, s: Summary) -> None:
    """把 project_root/rel（檔或資料夾）照相對路徑複製到 dst_root/rel 底下。"""
    src = os.path.join(project_root, rel)
    if not os.path.exists(src):
        s.warn(f"清單裡的路徑不存在：{rel}")
        return
    if os.path.isfile(src):
        _copy_one(src, os.path.join(dst_root, rel), s)
        return
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = sorted(x for x in dirnames if x not in _SKIP_DIRS)
        for fn in sorted(filenames):
            if fn.endswith(_SKIP_SUFFIXES):
                continue
            f = os.path.join(dirpath, fn)
            _copy_one(f, os.path.join(dst_root, os.path.relpath(f, project_root)), s)


def _total_mb(root: str) -> float:
    n = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            try:
                n += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return n / 1e6


# ── 入口 ────────────────────────────────────────────────────

def run(cfg: dict, project_root: str, db_path: str) -> Summary:
    """每一段各自接例外：一段失敗不影響其他段，也不影響啟動。"""
    s = Summary()
    root = cfg["root"]
    if not os.path.isdir(root):   # 不自動建：路徑打錯時建出一個空資料夾會看起來像成功
        s.warn(f"備份資料夾不存在：{root}（本次沒有備份）")
        return s
    try:
        backup_memory_db(db_path, root, s)
    except Exception as e:  # noqa: BLE001
        s.memory = "失敗"
        s.warn(f"記憶檔備份失敗：{type(e).__name__}: {e}")
    for group in cfg["items"]:
        _mirror_group(cfg, project_root, group, None, s)
    return s


def _rels(cfg: dict, group: str, name: str | None) -> list[str]:
    """items 的值可以是清單或「名字→路徑」；name 給了就只取那一項。"""
    v = cfg["items"][group]
    if isinstance(v, dict):
        return list(v.values()) if name is None else [v[name]]
    if name is not None:
        raise KeyError(f"{group} 不是具名項目，不能只取 {name}")
    return list(v)


def _mirror_group(cfg: dict, project_root: str, group: str, name: str | None, s: Summary) -> None:
    for rel in _rels(cfg, group, name):
        try:
            mirror(project_root, rel, os.path.join(cfg["root"], group), s)
        except Exception as e:  # noqa: BLE001
            s.warn(f"{rel} 備份失敗：{type(e).__name__}: {e}")


def _print(label: str, s: Summary, root: str, memory: bool) -> None:
    size = f"｜備份資料夾共 {_total_mb(root):.1f} MB（不會自動刪，記得手動清）" if os.path.isdir(root) else ""
    head = f"記憶 {s.memory or '—'}｜" if memory else ""
    print(f"💾 備份（{label}）：{head}新增 {s.added} 檔、改版 {s.versioned} 檔{size}")
    for w in s.warnings:
        print(f"⚠️ 備份警告：{w}")


def backup_items(cfg: dict, project_root: str, picks: list[tuple[str, str | None]], label: str) -> None:
    """工具用：只備指定項目。picks＝[(群組, 名字或 None＝整組)]，例 [("reports", "chat_probe")]。
    失敗只印警告、不丟例外（不得打斷工具本身）。"""
    if not cfg.get("enabled", True):
        return
    try:
        s = Summary()
        if not os.path.isdir(cfg["root"]):
            s.warn(f"備份資料夾不存在：{cfg['root']}（本次沒有備份）")
        else:
            for group, name in picks:
                _mirror_group(cfg, project_root, group, name, s)
        _print(label, s, cfg["root"], memory=False)
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 備份整段失敗（{label}，工具照常）：{type(e).__name__}: {e}")


def run_and_report(cfg: dict, project_root: str, db_path: str) -> None:
    """main.py 呼叫：一行摘要＋每個警告一行，印在對話視窗。"""
    if not cfg.get("enabled", True):
        return
    try:
        _print("啟動", run(cfg, project_root, db_path), cfg["root"], memory=True)
    except Exception as e:  # noqa: BLE001  任何意外都不得擋住啟動
        print(f"⚠️ 備份整段失敗（照常啟動）：{type(e).__name__}: {e}")
