# core/turn_log.py
"""
每一輪對話的紀錄（待辦 C24）：讓「某一場的某一輪」的 log、延遲、參數、對話全文能互相對回。

寫什麼、寫到哪（和每日 log 同一個資料夾，logger.LOG_DIR；工具改寫到自己的執行資料夾時一起跟過去）
  · turns-<啟動日>.jsonl：每輪一筆。場次、輪號、時間、類型、使用者原文、情境、她的回覆全文、
    token 數、首字延遲、總耗時、錯誤、這輪用的參數快照雜湊。
  · params-<啟動日>.jsonl：參數快照全文（core/run_snapshot.py）。每場第一輪寫一筆；之後每輪開始時比雜湊，
    變了（例：/test on 換成貪婪解碼）就再加一筆。turns 的 params 欄就是這裡的 digest。
  · 每日 log 與 timing-*.jsonl 的輪號由 logger.set_turn() 帶上（只標開輪的那條執行緒）。

對回的方法：用 session＋turn 在 turns／timing／每日 log 之間篩；params 用 digest 對。

失敗：寫紀錄失敗不得中斷對話；但不靜默——第一次失敗記一筆 WARNING（之後同類失敗不再重複洗版）。
對話全文要存是邪狼的裁定（261121-程式審查-01）；logs/ 不上 GitHub（.gitignore）。
"""
from __future__ import annotations

import json
import os
from datetime import datetime

from core import logger as _log
from core.run_snapshot import digest, snapshot

_logger = _log.setup_logger("TurnLog")


class TurnLog:
    def __init__(self, persona, llm) -> None:
        self.persona = persona
        self.llm = llm
        self.n = 0
        self._digest: str | None = None
        self._warned = False
        self._prev_call = None

    # ── 對外 ─────────────────────────────────────────────────

    def begin(self) -> int:
        """一輪開始：輪號 +1、標上本執行緒、必要時追加參數快照。回傳輪號。"""
        self.n += 1
        self._prev_call = getattr(self.llm, "last_call", None)   # end() 用來分辨這輪有沒有真的呼叫 LLM
        _log.set_turn(self.n)
        _logger.info(f"第 {self.n} 輪開始")
        try:
            snap = snapshot(self.persona, self.llm)
            d = digest(snap)
            if d != self._digest:
                self._write("params", {"ts": self._now(), "session": _log.SESSION, "from_turn": self.n,
                                       "digest": d, "snapshot": snap})
                self._digest = d
        except Exception as e:  # noqa: BLE001
            self._fail("參數快照", e)
        return self.n

    def end(self, *, kind: str, source: str | None, user: str, reply: str | None,
            situation: str | None = None) -> None:
        """一輪結束：寫 turns 一筆、清掉輪號。reply 為空或 None＝她這輪沒有回應（原因看 error）。"""
        try:
            call = getattr(self.llm, "last_call", None)
            # 還是上一輪那個 dict＝這輪在呼叫 LLM 之前就失敗了：不拿上一輪的數字冒充
            call = {} if call is None or call is self._prev_call else call
            usage = call.get("usage") or {}
            self._write("turns", {
                "ts": self._now(), "session": _log.SESSION, "turn": self.n,
                "kind": kind, "source": source,
                "user": user, "situation": situation, "reply": reply,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "ttft_ms": call.get("ttft_ms"), "total_ms": call.get("total_ms"),
                "error": call.get("error"), "params": self._digest,
            })
        except Exception as e:  # noqa: BLE001
            self._fail("輪次紀錄", e)
        finally:
            _log.set_turn(None)

    # ── 內部 ─────────────────────────────────────────────────

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def _write(kind: str, rec: dict) -> None:
        os.makedirs(_log.LOG_DIR, exist_ok=True)
        path = os.path.join(_log.LOG_DIR, f"{kind}-{_log.START_DAY}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _fail(self, what: str, e: Exception) -> None:
        if not self._warned:
            self._warned = True
            _logger.warning(f"{what}寫入失敗（對話照常；之後同類失敗不再重複提示）：{type(e).__name__}: {e}")
