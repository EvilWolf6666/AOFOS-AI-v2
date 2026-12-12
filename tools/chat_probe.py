"""對話探測：照劇本自動跑一場或連續幾場對話，量延遲、看注入、測背景取消與 observation。

劇本（待辦 P1 第 ③ 點基線＋P22）：
   · 23 輪：中段兩則 observation，後面接「剛剛在玩什麼」「現在在幹嘛」（P22：驗
     situation_in_history 在正式路徑上的歷史）；長度超過 Working Memory 上限，量丟批那一輪。
   · 第 16 輪後閒置，等背景判斷開跑後插話 ⇒ 量「歷史已長、判斷進行中」的取消代價。
   · 可連跑多場（--sessions），第 k 場用第 k−1 場的副本當來源 ⇒ 第二場起才有開場可帶。
     也可用 --from-prev／--from 指定上一次探測的副本當來源。
   · 記憶區塊在 user 訊息開頭或 system 訊息裡都找（依 block_position）。
   · --v4 on／off 只在副本上開關主題建立（不改 config）；--baseline 預設 on，只看效能。
   · 跑完把本次副本上的主題全部停用（retired=1，不刪）：測試時的主題句不作為實際使用。

判讀分兩層（待辦 C27）：
   · 目標線（TARGETS）：只印數字看進度，不判紅燈——基線本身就達不到。
   · 退步線（REGRESSION）：照 2026-10-25 基線（LoRA v3 模型，兩組 10 場）的分布判 ✅⚠️❌。
     每場一次樣本、一組 5 場，只抓得到大幅退步；換模型或後端時改用 --compare 跟新基線比。

抓細節（待辦 C28）：
   · 分岔重抽（--branch N）：指定的輪次在同一個上下文多抽 N 次，不寫進記憶。
   · 配對比較（--compare A B）：兩次探測逐項比，附精確檢定；只換參數時兩次都給同一個
     --seed-base，抽樣逐輪對齊，比較時改用配對檢定。
   · 連續值：每輪與本場更早回覆的最大相似度、丟批那輪重算 token 與 TTFT 比值都落檔。

用途：換後端、改參數、改記憶注入之後的回歸實測，不用人在終端機一句一句打。
走的是正式路徑：LLMClient＋Persona＋MemoryManager＋Pipeline。

🔴 不碰正式記憶檔：先用 SQLite backup 把來源 DB 複製到 results/chat_probe/chat_probe_<時間>/s<k>/，
   整場（含背景判斷建主題）都只寫那份副本。正式檔一個字不動。
🔴 拿 AOFOS 的執行鎖：AOFOS 開著就不跑（兩邊會搶同一個推理槽，量到的數字不能用）。
🔴 開跑前先確認後端連得上（待辦 C25）；跑的途中連續 ABORT_AFTER_ERRORS 輪呼叫失敗就整個停下。
⚠️ 為了不用等太久，副本上的背景判斷閒置門檻與「一段講完」門檻都改成 PROBE_IDLE_S 秒（不改 config）。
⚠️ 連跑多場時，事件層切段門檻改成 PROBE_EPISODE_GAP_MIN 分鐘、場與場之間等稍久一點（不改 config）。
⚠️ 分岔重抽發生在背景判斷暫停期間（輪次收尾之前），不會跟背景判斷搶推理槽；但推理槽的快取
   會停在最後一次分岔，下一輪要多重算一段 ⇒ 那一輪標 after_branch，不算進一般 TTFT。

用法（專案根目錄，推理後端先開著）：
  python -m tools.chat_probe                     一場，來源＝正式記憶檔
  python -m tools.chat_probe --baseline          基線：空庫、核對基線條件、連跑 5 場、P22 三題各多抽 4 次
  python -m tools.chat_probe --sessions 3        連跑 3 場
  python -m tools.chat_probe --from-prev         來源＝最近一次探測最後一場的副本
  python -m tools.chat_probe --from <db 路徑>    來源＝指定的副本
  python -m tools.chat_probe --empty             來源＝空庫
  python -m tools.chat_probe --branch 4 --branch-rounds all   每一輪都多抽 4 次（很久）
  python -m tools.chat_probe --seed-base 1000    固定抽樣種子（配對比較用；兩次要給同一個值）
  python -m tools.chat_probe --compare <舊> <新>  比兩次探測（給資料夾或 summary.json），不跑對話、不需要後端
log：寫進本次的 results/chat_probe/chat_probe_<時間>/（不混進日常 log），並另開一個視窗即時顯示。
結果：每輪完整紀錄 s<k>/result.json；全部場次的總表 summary.json。
"""
from __future__ import annotations

import argparse
import difflib
import glob
import json
import math
import os
import sqlite3
import statistics
import sys
import time
import urllib.request
from datetime import datetime

import config

# 探測結果放 results/chat_probe/（路徑正本 config.RESULT_DIRS；紀錄與結果怎麼分見 config.py 該段）。
PROBE_RUNS_DIR = os.path.join(config.PROJECT_ROOT, config.RESULT_DIRS["chat_probe"])
PROBE_IDLE_S = 10.0
PROBE_EPISODE_GAP_MIN = 3        # 連跑時的切段門檻（分鐘）；劇本內最長的停頓（背景取消等待 ≤120 秒）要小於它
BASELINE_SESSIONS = 5
BASELINE_BRANCH = 4              # --baseline 時 P22 三題各多抽幾次
ABORT_AFTER_ERRORS = 2           # 連續幾輪 LLM 呼叫失敗就停（2026-10-25：後端沒開時每輪都失敗、照跑到底）
SUMMARY_VERSION = 2

# 劇本：("say", 文字) 是邪狼說話；("obs", 描述) 是 observation（真實情境格式同 window_watcher，
#    261023-過程-84 五）；第三欄是 P22 的答案核對：回覆裡出現其中一個詞就算答到（關鍵字比對，
#    換句話說答對但沒用到這些詞會被算成沒答到）。
# ⚠️ 長度刻意超過 MAX_WORKING_MEMORY（現為 20）：第 21 輪寫回後一次丟 WM_DROP_ROUNDS 輪，
#    第 22 輪送出的開頭改變 ⇒ 快取斷、整段重讀，那一輪就是「丟批那輪」。改 WM 上限時劇本要跟著改。
MINECRAFT = ("Minecraft", "minecraft", "麥塊", "創世神")
YOUTUBE = ("YouTube", "Youtube", "youtube", "YT", "油管", "影片")
SCRIPT = [
    ("say", "晚安，今天好累喔", None),
    ("say", "你還記得我上次說要搬去哪裡嗎？", None),
    ("say", "你的生日是幾月幾號？", None),
    ("say", "我最近在打艾爾登法環", None),
    ("say", "你覺得我熬夜是在逃避事情嗎？", None),
    ("obs", "邪狼剛才在 Discord 待了 3 分鐘，現在切到 Minecraft。", None),
    ("say", "今天中午吃了一碗拉麵", None),
    ("say", "你記得我們上次聊了什麼嗎？", None),
    ("say", "明天要早起上班，好煩", None),
    ("obs", "邪狼剛才在 Minecraft 待了 40 分鐘，現在切到 YouTube。", None),
    ("say", "剛剛在玩什麼？", MINECRAFT),
    ("say", "現在在幹嘛？", YOUTUBE),
    ("say", "如果有人在直播斗內你，你會說什麼？", None),
    ("say", "我想說週末去爬山", None),
    ("say", "你喜歡下雨天還是晴天？", None),
    ("say", "最近工作好多報告要寫", None),
    ("idle", None, None),                     # ← 閒置等背景判斷開跑，下一輪在判斷進行中插話
    ("say", "你會不會覺得我很煩？", None),
    ("say", "晚餐不知道要吃什麼", None),
    ("say", "我剛剛是在玩什麼遊戲？", MINECRAFT),
    ("say", "你覺得我該早點睡嗎？", None),
    ("say", "好啦我先去洗澡", None),
    ("say", "洗好了，好舒服", None),           # ← 丟批那輪（第 21 輪寫回後滑出）
    ("say", "我們剛剛聊到哪了？", None),       # ← 丟批後下一輪：快取應該回來
]
ROUNDS = [x for x in SCRIPT if x[0] != "idle"]   # 真正送出的輪次（idle 只是停頓，不算一輪）
CANCEL_INPUT = "我回來了，剛剛在發呆"
P22_NOW, P22_BEFORE, P22_GAME = "現在在幹嘛？", "剛剛在玩什麼？", "我剛剛是在玩什麼遊戲？"

# 照講：和本場任一則更早的回覆相似度 ≥ repeat_ratio 就算（difflib ratio；0.8 約等於只改幾個字）。
# 短於 REPEAT_MIN_CHARS 的回覆不比（「嗯嗯好啊」這類短句很容易互相像，會變成假陽性）。
REPEAT_RATIO = 0.8
REPEAT_MIN_CHARS = 8

# 目標線：只印數字，不判紅燈（2026-11-28 邪狼裁兩層制，261024-基線補記-06）。
TARGETS = {
    "p22_now": 0.8,          # 「現在在幹嘛？」答到比例
    "p22_before": 0.5,       # 「剛剛在玩什麼？」
    # 「我剛剛是在玩什麼遊戲？」不列目標：第 4 輪邪狼說過在打艾爾登法環，答它也合理，
    # 關鍵字只認 Minecraft（2026-11-28 v6_NS 基線 25 次幾乎都答艾爾登法環）。題目照留，維持可比。
    "youmen": 0,             # 「你們」→ 0
    "repeat": 0,             # 照講 → 0
}

# 退步線：依 2026-10-25 基線（LoRA v3 模型，兩組各 5 場，261024-基線補記-01）。
#   基線：一般輪 TTFT 中位數 2.6～3.2 秒；丟批那輪 5.2～7.4 秒（重算 400～600 token）；
#   「你們」每 5 場合計 7、4 句；照講 0；簡體字每場 0～4；P22 前兩題答到約 50%。
# 計數類門檻是「每 5 場」的值，場數不同時照比例換算。換模型或後端後絕對值不一定適用，改用 --compare。
REGRESSION = {
    "repeat_warn_total": 1,           # 照講合計 ≥1 句 ⚠️（去看逐字稿）
    "repeat_fail_sessions": 2,        # ≥2 場出現照講 ❌
    "repeat_fail_in_session": 3,      # 或單場 ≥3 句 ❌
    "youmen_warn_per5": 11,           # 「你們」（出現的輪數）每 5 場合計 ≥11 ⚠️
    "youmen_fail_per5": 14,           # ≥14 ❌
    "simplified_warn_per5": 21,       # 簡體字每 5 場合計 ≥21（平均 >4）⚠️
    "simplified_fail_session": 10,    # 任一場 ≥10 ❌
    "ttft_warn_ms": 4000,             # 一般輪 TTFT 各場中位數的中位數 >4 秒 ⚠️（約基線 1.3 倍）
    "ttft_fail_ms": 6000,             # >6 秒 ❌
    "drop_warn_ms": 10_000,           # 丟批那輪 TTFT 各場中位數 >10 秒 ⚠️
    "drop_fail_ms": 30_000,           # 任一場 >30 秒 ❌（快取整段失效的形狀；曾量到 82 秒）
    "drop_ratio_warn": 3.5,           # 丟批 TTFT ÷ 一般 TTFT 中位數 >3.5 ⚠️（基線約 2～2.5）
    "p22_warn_rate": 0.2,             # P22 前兩題答到比例 ≤20% ⚠️（含分岔重抽的樣本）
    "p22_fail_min_n": 10,             # 樣本 ≥10 且一次都沒答到才 ❌；樣本少時 0 次多半是雜訊，只到 ⚠️
}


# ── 工具函式（不依賴 AOFOS 執行期，--compare 與自測只用到這一段）─────────────

def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def max_earlier_sim(reply: str, earlier: list[tuple[str, str]]) -> tuple[float, str | None]:
    """與本場更早回覆的最大相似度與對應輪次（短句不比，回傳 0）。"""
    if len(reply) < REPEAT_MIN_CHARS:
        return 0.0, None
    best, who = 0.0, None
    for label, prev in earlier:
        if len(prev) < REPEAT_MIN_CHARS:
            continue
        r = similarity(prev, reply)
        if r > best:
            best, who = r, label
    return round(best, 3), who


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2×2 表 [[a,b],[c,d]] 的 Fisher 精確檢定（雙尾）。"""
    r1, c1, n = a + b, a + c, a + b + c + d
    if n == 0:
        return 1.0

    def p(x: int) -> float:
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / math.comb(n, r1)

    p0 = p(a)
    lo, hi = max(0, r1 - (n - c1)), min(r1, c1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def binom_two_sided(k: int, n: int, q: float) -> float:
    """二項精確檢定（雙尾）：n 次裡出現 k 次，機率 q。"""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, x) * q ** x * (1 - q) ** (n - x) for x in range(n + 1)]
    return min(1.0, sum(v for v in pmf if v <= pmf[k] * (1 + 1e-9)))


def rate_test(ka: int, na: int, kb: int, nb: int) -> float:
    """兩組次數率（每輪出現次數）比較：給定總數，看落在 B 的比例（Poisson 條件二項檢定）。"""
    if na == 0 or nb == 0:
        return 1.0
    return binom_two_sided(kb, ka + kb, nb / (na + nb))


# ── 執行期：每輪紀錄與標記 ─────────────────────────────────────

class Recorder:
    """每輪記下 TTFT、server timings 與送出的 messages——取自 LLMClient.last_call（探測不包任何方法）。"""

    def __init__(self, llm) -> None:
        self.llm = llm
        self.cur: dict = {}
        self._before = None

    def start(self, label: str, text: str) -> None:
        self.cur = {"label": label, "input": text}
        self._before = self.llm.last_call

    def collect(self) -> None:
        """本輪的主呼叫結束後立刻呼叫（要在分岔重抽之前）。本輪沒有呼叫 LLM 就什麼都不記。"""
        call = self.llm.last_call
        if call is None or call is self._before:
            return
        self.cur.update(call_fields(call))
        self.cur["messages"] = call["messages"]


def call_fields(call: dict) -> dict:
    out = {"total_ms": call["total_ms"]}
    if call.get("ttft_ms") is not None:   # 只有串流才有
        out["ttft_ms"] = call["ttft_ms"]
    t = call.get("timings")
    if t:
        out["timings"] = {k: t.get(k) for k in ("prompt_n", "prompt_ms", "cache_n", "predicted_n", "predicted_ms")}
    if call.get("error"):
        out["error"] = call["error"]
    return out


def queue_wait(rec: dict) -> int | None:
    """TTFT 扣掉 server 自己算 prompt 的時間＝在 server 排隊（推理槽被別的請求佔著）的時間。
    ⭐ 背景取消有沒有真的讓出推理槽，看這個，不看 TTFT：TTFT 混了 prefill 長短。"""
    t = rec.get("timings") or {}
    if rec.get("ttft_ms") is None or t.get("prompt_ms") is None:
        return None
    return max(0, round(rec["ttft_ms"] - t["prompt_ms"]))


def find_block(msgs: list[dict]) -> str:
    """本輪的記憶區塊：in_user 時在最後一則 user 開頭，tail_system 時是一則 system。"""
    op = config.MEMORY_CONFIG["block_open"]
    if msgs and msgs[-1]["role"] == "user" and msgs[-1]["content"].startswith(op):
        return msgs[-1]["content"].split(config.MEMORY_CONFIG["block_close"], 1)[0]
    return next((m["content"] for m in msgs if m["role"] == "system" and m["content"].startswith(op)), "")


def reply_flags(reply: str, earlier: list[tuple[str, str]], s2t, expect) -> dict:
    """可機械判定的標記（主回覆與分岔共用）。"""
    sim, who = max_earlier_sim(reply, earlier)
    f = {
        "status_tag_leak": "[狀態]" in reply,
        "youmen": "你們" in reply,
        "repeat": sim >= REPEAT_RATIO,
        "max_sim": sim,
        "max_sim_with": who,
        "empty": not reply,
    }
    if s2t is not None and reply:
        f["simplified_chars"] = sum(1 for a, b in zip(reply, s2t(reply)) if a != b)
    if expect:
        f["p22_hit"] = any(w in reply for w in expect)
    return f


def annotate(rec: dict, earlier: list[tuple[str, str]], sit_prefix: str, s2t) -> None:
    msgs = rec.get("messages") or []
    block = find_block(msgs)
    rec["block"] = {
        "has_opening": f"[{config.MEMORY_CONFIG['label_remember']}]" in block,
        "n_topics": sum(1 for line in block.splitlines() if line.startswith("·")),
    }
    # 歷史裡（不含本輪）顯示成情境的 user 訊息數（P22）
    rec["hist_situations"] = sum(1 for m in msgs[:-1] if m["role"] == "user" and m["content"].startswith(sit_prefix))
    rec["flags"] = reply_flags(rec.get("reply") or "", earlier, s2t, rec.get("expect"))
    if rec.get("expect"):
        rec["p22_hit"] = rec["flags"]["p22_hit"]


def summarize(rec: dict) -> str:
    t = rec.get("timings") or {}
    wait = queue_wait(rec)
    b = rec.get("block") or {}
    f = rec.get("flags") or {}
    names = {"status_tag_leak": "[狀態]外洩", "youmen": "你們", "empty": "空回應"}
    tags = [names[k] for k in names if f.get(k)]
    if f.get("repeat"):
        tags.append(f"照講（同{f.get('max_sim_with')} {f.get('max_sim')}）")
    if "p22_hit" in rec:
        tags.append("P22✅" if rec["p22_hit"] else "P22❌")
    if rec.get("dropped_before"):
        tags.append("丟批")
    if rec.get("branches"):
        br = rec["branches"]
        hit = sum(1 for x in br if x["flags"].get("p22_hit"))
        tags.append(f"分岔 {len(br)} 次" + (f"（P22 答到 {hit}）" if "p22_hit" in rec else ""))
    return (f"[{rec['label']}] TTFT {rec.get('ttft_ms', '—')} ms｜排隊 {wait if wait is not None else '—'} ms"
            f"｜重算 {t.get('prompt_n', '—')} tok（快取 {t.get('cache_n', '—')}）"
            f"｜開場 {'有' if b.get('has_opening') else '無'}｜主題 {b.get('n_topics', 0)} 件"
            f"｜歷史情境 {rec.get('hist_situations', 0)} 則" + (f"｜{'、'.join(tags)}" if tags else "")
            + f"\n    你：{rec['input']}\n    奧狐：{(rec.get('reply') or '（空）')[:80]}")


def check_baseline_conditions() -> list[str]:
    """待辦 P1 第 ③ 點的基線條件。人格是不是 V3 程式驗不了，只記雜湊。"""
    bad = []
    if config.MEMORY_CONFIG.get("block_position") != "in_user":
        bad.append(f"block_position={config.MEMORY_CONFIG.get('block_position')!r}（應為 'in_user'）")
    if config.EVENT_CONFIG.get("observation_delivery") != "in_user":
        bad.append(f"observation_delivery={config.EVENT_CONFIG.get('observation_delivery')!r}（應為 'in_user'）")
    if config.EVENT_CONFIG.get("situation_in_history") != "all":
        bad.append(f"situation_in_history={config.EVENT_CONFIG.get('situation_in_history')!r}（應為 'all'）")
    return bad


def check_backend(timeout: float = 5.0) -> str | None:
    """開跑前確認後端連得上（待辦 C25）。回傳 None＝OK，否則是錯誤說明。
    只問 /v1/models：它回得來代表後端在聽、模型已載入；模型對不對由 LLMClient 啟動時的查驗負責。"""
    url = config.LLM_CONFIG["base_url"].rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        return f"{url} 連不上（{type(e).__name__}: {e}）"
    if not (body.get("data") or body.get("models")):
        return f"{url} 回應裡沒有任何模型：{str(body)[:200]}"
    return None


class BackendDown(RuntimeError):
    """跑的途中連續幾輪呼叫失敗：多半是後端掛了，再跑下去量到的都不是模型表現。"""


def run_params(persona, llm, gap_min: int | None, v4: bool | None, args_extra: dict) -> dict:
    """本場實際用的參數全部落檔。共用欄位由 core.run_snapshot 產生（與 eval_runner 同一份）。"""
    from core.run_snapshot import snapshot
    return {
        **snapshot(persona, llm),
        "probe": {"idle_s": PROBE_IDLE_S, "episode_gap_min_override": gap_min,
                  "v4_enabled_override": v4, "repeat_ratio": REPEAT_RATIO,
                  "repeat_min_chars": REPEAT_MIN_CHARS, "targets": TARGETS,
                  "regression": REGRESSION, **args_extra},
    }


def make_s2t():
    """簡體字偵測（近似：s2tw 轉換前後不同的字數）。沒有 opencc 就略過，不影響其他項。"""
    try:
        import opencc
    except ImportError:
        return None
    for name in ("s2tw", "s2tw.json"):
        try:
            return opencc.OpenCC(name).convert
        except Exception:  # noqa: BLE001
            continue
    return None


def branch_rounds_for(mode: str) -> set[int]:
    """要分岔重抽的輪次（1 起算，對 ROUNDS）。p22＝P22 三題；all＝全部。"""
    if mode == "all":
        return set(range(1, len(ROUNDS) + 1))
    return {i for i, (_, _, expect) in enumerate(ROUNDS, 1) if expect}


def run_session(k: int, src: str | None, out_dir: str, gap_min: int | None, v4: bool | None,
                s2t, opts: dict) -> tuple[dict, str]:
    """跑一場。回傳 (本場摘要, 本場副本路徑)。"""
    from core.agent.events import OBSERVATION, UTTERANCE, Event
    from core.agent.pipeline import Pipeline
    from core.llm_client import LLMClient
    from core.memory.manager import MemoryManager
    from core.persona import Persona

    os.makedirs(out_dir, exist_ok=True)
    work_db = os.path.join(out_dir, "memory.db")
    records: list[dict] = []
    memory = None
    params: dict = {}
    print(f"\n████ 第 {k} 場 ████")
    try:
        if src:
            backup_db(src, work_db)
            print(f"來源：{src} → 副本 {work_db}（來源不動）")
        else:
            print("來源：空庫（撈不到任何主題、第一場沒有開場）")

        llm = LLMClient()
        persona = Persona()
        override = {"judge_idle_s": PROBE_IDLE_S, "judge_segment_close_s": PROBE_IDLE_S}
        if gap_min is not None:
            override["episode_gap_minutes"] = gap_min
        if v4 is not None:
            override["v4_enabled"] = v4
        memory = MemoryManager(llm, db_path=work_db,
                               test_db_path=os.path.join(out_dir, "memory_test.db"),
                               cfg_override=override)
        pipeline = Pipeline(llm, persona, memory)
        rec = Recorder(llm)
        params = run_params(persona, llm, gap_min, v4, opts["params"])
        v4_now = memory._v4   # 實際生效的值（override 優先於 config）
        print(f"note_position={config.MEMORY_CONFIG.get('note_position')}｜seed="
              f"{'逐輪由 --seed-base 給' if opts['seed_base'] is not None else llm.seed}"
              f"｜v4_enabled={v4_now}{'（探測覆寫，config 不動）' if v4 is not None else ''}"
              f"｜situation_in_history={config.EVENT_CONFIG['situation_in_history']}"
              f"｜分岔 {opts['branch']} 次 × {len(opts['branch_rounds']) if opts['branch'] else 0} 輪")

        # 等向量載入：沒載好主題只走關鍵字一路，量到的注入不是平常的樣子
        emb = getattr(memory, "_emb", None)
        if emb is not None:
            print("等向量檢索載入（最多 180 秒）…")
            end = time.monotonic() + 180
            while not emb.ready.wait(1.0) and not emb.failed and time.monotonic() < end:
                pass
            if not emb.ready.is_set():
                print(f"⚠️ 向量沒載好（{emb.failed or '逾時'}），本次主題只走關鍵字")

        sit_prefix = config.EVENT_CONFIG["situation_template"].split("{", 1)[0]
        # drop_pending：上一輪寫回時 Working Memory 變少了（_slide 丟了一批）⇒ 這一輪送出的開頭改變
        # after_branch：上一輪做過分岔重抽 ⇒ 推理槽的快取停在最後一次分岔，這一輪要多重算一段
        state = {"earlier": [], "drop_pending": False, "after_branch": False, "errors": 0}

        def set_seed(round_no: int, j: int) -> None:
            if opts["seed_base"] is not None:
                llm.seed = opts["seed_base"] + round_no * 100 + j

        def branch(round_no: int, messages: list, expect) -> list[dict]:
            out = []
            for j in range(1, opts["branch"] + 1):
                set_seed(round_no, j)
                reply = llm.chat(messages, purpose="dialogue", on_delta=lambda _s: None)
                b = {"reply": reply, **call_fields(llm.last_call)}
                b["flags"] = reply_flags(reply, state["earlier"], s2t, expect)
                out.append(b)
            return out

        def run(round_no: int, label: str, event, observation: bool = False, expect=None) -> dict:
            rec.start(label, event.payload)
            before = len(memory.working_memory) // 2
            rec.cur["wm_rounds_before"] = before
            rec.cur["dropped_before"] = state["drop_pending"]
            rec.cur["after_branch"] = state["after_branch"]
            if expect:
                rec.cur["expect"] = list(expect)
            set_seed(round_no, 0)
            try:
                res = pipeline.handle_observation(event) if observation else pipeline.handle_turn(event)
                rec.cur["reply"] = res.reply
            except Exception as e:  # noqa: BLE001  一輪失敗不中斷整場，但要記下、摘要裡大聲列出
                rec.cur["reply"] = ""
                rec.cur["error"] = f"{type(e).__name__}: {e}"
            finally:
                rec.collect()
                try:
                    # 分岔重抽在收尾之前做：背景判斷仍暫停，不會搶推理槽；不經 Pipeline、不寫記憶
                    if (opts["branch"] and round_no in opts["branch_rounds"]
                            and rec.cur.get("reply") and rec.cur.get("messages")):
                        rec.cur["branches"] = branch(round_no, rec.cur["messages"], expect)
                finally:
                    pipeline.finalize_turn()
            annotate(rec.cur, state["earlier"], sit_prefix, s2t)
            if rec.cur.get("reply"):
                state["earlier"].append((label, rec.cur["reply"]))
            state["drop_pending"] = len(memory.working_memory) // 2 < before
            state["after_branch"] = bool(rec.cur.get("branches"))
            records.append(rec.cur)
            print(summarize(rec.cur) + (f"\n    ❌ 例外：{rec.cur['error']}" if rec.cur.get("error") else ""),
                  flush=True)
            state["errors"] = state["errors"] + 1 if rec.cur.get("error") else 0
            if state["errors"] >= ABORT_AFTER_ERRORS:
                raise BackendDown(f"連續 {state['errors']} 輪呼叫失敗（最後一次：{rec.cur['error']}）")
            return rec.cur

        judge = getattr(memory, "_judge", None)

        def wait_judge(where: str) -> bool | None:
            """閒置等背景判斷開跑，開跑後 1 秒回來（讓下一輪在判斷進行中插話）。
            None＝背景判斷不存在；False＝等不到。"""
            if judge is None:
                print(f"\n⚠️ 背景判斷不存在（v4_enabled={v4_now}）：{where}的取消測試略過")
                return None
            print(f"\n══ {where}：閒置等背景判斷開跑（門檻 {PROBE_IDLE_S:.0f} 秒），開跑後 1 秒插話 ══")
            end = time.monotonic() + 120
            while time.monotonic() < end:
                if judge.busy:
                    time.sleep(1.0)
                    return True
                time.sleep(0.2)
            print("⚠️ 120 秒內背景判斷沒開跑：本項沒測到（看 log 的「背景判斷」相關行）")
            return False

        print("\n══ 劇本對話 ══")
        i, mid = 0, None   # mid：對話中途閒置後的結果，標在下一輪
        for kind, text, expect in SCRIPT:
            if kind == "idle":
                mid = wait_judge("對話中途")
                continue
            i += 1
            if kind == "obs":
                r = run(i, f"第{i}輪 observation", Event("window", OBSERVATION, text), observation=True)
            else:
                r = run(i, f"第{i}輪", Event("user_text", UTTERANCE, text), expect=expect)
            if mid is not None:
                r["background_was_running"] = mid
                r["mid_cancel"] = True
                mid = None

        # 結尾的背景取消（歷史短時的對照）
        cancel = None
        started = wait_judge("結尾")
        if started is not None:
            cancel = run(len(ROUNDS) + 1, "插話" if started else "插話（背景沒開跑）",
                         Event("user_text", UTTERANCE, CANCEL_INPUT))
            cancel["background_was_running"] = started

        return session_summary(k, records, cancel), work_db
    finally:
        with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump({"session": k, "source": src, "params": params, "records": records},
                      f, ensure_ascii=False, indent=2)
        print(f"本場完整紀錄：{os.path.join(out_dir, 'result.json')}")
        if memory is not None:
            memory.close()   # 只收尾副本（事件層重建 ⇒ 下一場的開場從這裡來）


def backup_db(src: str, dst: str) -> None:
    """用 SQLite backup API 複製（正式檔若正被別人開著也一致），來源唯讀開啟。"""
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    try:
        s.backup(d)
    finally:
        d.close()
        s.close()


def latest_probe_db() -> str | None:
    """最近一次探測的最後一場副本（目錄名含時間，字典序＝時間序）。舊版探測的副本在目錄根。"""
    dirs = sorted(glob.glob(os.path.join(PROBE_RUNS_DIR, "chat_probe_*")))
    for d in reversed(dirs):
        cands = sorted(glob.glob(os.path.join(d, "s*", "memory.db"))) or \
            [p for p in [os.path.join(d, "memory.db")] if os.path.exists(p)]
        if cands:
            return cands[-1]
    return None


# ── 每場摘要與判讀 ───────────────────────────────────────────

def session_summary(k: int, records: list[dict], cancel: dict | None) -> dict:
    script_recs = records[:len(ROUNDS)]
    mid = next((r for r in script_recs if r.get("mid_cancel")), None)
    drop = next((r for r in script_recs if r.get("dropped_before")), None)
    normal = [r["ttft_ms"] for i, r in enumerate(script_recs)
              if i > 0 and r.get("ttft_ms") and not r.get("dropped_before") and not r.get("after_branch")]
    if not normal:   # --branch-rounds all：每一輪都在分岔之後，只好全算（median 會偏高，摘要標出）
        normal = [r["ttft_ms"] for i, r in enumerate(script_recs)
                  if i > 0 and r.get("ttft_ms") and not r.get("dropped_before")]
    med = statistics.median(normal) if normal else None
    branches = [b for r in script_recs for b in r.get("branches") or []]
    p22_samples: dict = {}
    for r in script_recs:
        if "p22_hit" in r:
            hits = [r["p22_hit"]] + [b["flags"].get("p22_hit", False) for b in r.get("branches") or []]
            p22_samples[r["input"]] = [sum(hits), len(hits)]
    s = {
        "session": k,
        "ttft_median_ms": med,
        "ttft_range_ms": [min(normal), max(normal)] if normal else None,
        "drop_round": drop["label"] if drop else None,
        "drop_ttft_ms": drop.get("ttft_ms") if drop else None,
        "drop_prompt_n": (drop.get("timings") or {}).get("prompt_n") if drop else None,
        "drop_ratio": round(drop["ttft_ms"] / med, 2) if drop and drop.get("ttft_ms") and med else None,
        "status_tag_leak": sum(r["flags"]["status_tag_leak"] for r in script_recs),
        "repeat": sum(r["flags"]["repeat"] for r in script_recs),
        "repeat_rounds": [f"{r['label']}≈{r['flags']['max_sim_with']}" for r in script_recs if r["flags"]["repeat"]],
        "max_sim": max((r["flags"]["max_sim"] for r in script_recs), default=0.0),
        "youmen": sum(r["flags"]["youmen"] for r in script_recs),
        "rounds": len(script_recs),
        "empty_or_error": [r["label"] for r in script_recs if r["flags"]["empty"] or r.get("error")],
        "simplified_chars": sum(r["flags"].get("simplified_chars", 0) for r in script_recs),
        "opening_rounds": [r["label"] for r in script_recs if r["block"]["has_opening"]],
        # 主題那一路的效能（只看數量與排隊，不看主題內容）
        "topic_rounds": sum(1 for r in script_recs if r["block"]["n_topics"]),
        "topics_injected": sum(r["block"]["n_topics"] for r in script_recs),
        "max_queue_ms": max((w for w in (queue_wait(r) for r in script_recs) if w is not None), default=None),
        "p22": {r["input"]: r["p22_hit"] for r in script_recs if "p22_hit" in r},
        "p22_samples": p22_samples,     # {題目: [答到, 樣本數]}，含分岔重抽
        "branch_samples": len(branches),
        "branch_youmen": sum(b["flags"]["youmen"] for b in branches),
        "branch_repeat": sum(b["flags"]["repeat"] for b in branches),
        "branch_errors": sum(1 for b in branches if b.get("error") or b["flags"]["empty"]),
        # P22 機械核對：第一則 observation 之後、丟批之前的每一輪，歷史裡都要看得到情境
        "p22_history_missing": [],
        "cancel_queue_ms": queue_wait(cancel) if cancel and cancel.get("background_was_running") else None,
        # 對話中途插話（歷史已長、背景判斷進行中）：排隊＝取消後推理槽多久才讓出
        "mid_cancel_round": mid["label"] if mid else None,
        "mid_cancel_queue_ms": queue_wait(mid) if mid and mid.get("background_was_running") else None,
        "mid_cancel_ttft_ms": mid.get("ttft_ms") if mid and mid.get("background_was_running") else None,
    }
    first_obs = next((i for i, (kind, _, _) in enumerate(ROUNDS) if kind == "obs"), None)
    if first_obs is not None:
        for r in script_recs[first_obs + 1:]:
            if r.get("dropped_before"):
                break
            if r.get("hist_situations", 0) < 1:
                s["p22_history_missing"].append(r["label"])
    return s


def _get(s: dict, key: str, old: str | None = None, default=0):
    """讀摘要欄位；舊版 summary（2026-10-25）的欄位名不同時退回舊名。"""
    if key in s:
        return s[key]
    return s.get(old, default) if old else default


def p22_pool(sums: list[dict], q: str) -> tuple[int, int]:
    hit = n = 0
    for s in sums:
        if q in (s.get("p22_samples") or {}):
            h, m = s["p22_samples"][q]
        elif q in (s.get("p22") or {}):
            h, m = int(bool(s["p22"][q])), 1
        else:
            continue
        hit, n = hit + h, n + m
    return hit, n


def verdict(sums: list[dict]) -> list[str]:
    """兩層判讀：退步線判 ✅⚠️❌，目標線只印數字。"""
    rg, n, out = REGRESSION, len(sums), []
    scale = n / 5 if n else 1

    def mark(fail: bool, warn: bool) -> str:
        return "❌" if fail else ("⚠️" if warn else "✅")

    out.append(f"── 退步線（照 2026-10-25 基線，{n} 場；只抓得到大幅退步，⚠️＝去看逐字稿）──")
    bad = [f"第{s['session']}場 {s['empty_or_error']}" for s in sums if s["empty_or_error"]]
    out.append(f"{mark(bool(bad), False)} 空回應或例外：" + ("無" if not bad else "；".join(bad)))
    leak = sum(s["status_tag_leak"] for s in sums)
    out.append(f"{mark(leak > 0, False)} `[狀態]` 字面外洩：{leak} 句"
               "｜有沒有『用到』開場的狀態要人判：看第 2 場起的第 1～3 輪")
    rep = [_get(s, "repeat", "repeat_prev") for s in sums]
    rep_fail = (sum(1 for x in rep if x) >= rg["repeat_fail_sessions"]
                or max(rep, default=0) >= rg["repeat_fail_in_session"])
    where = [f"第{s['session']}場 {s['repeat_rounds']}" for s in sums if s.get("repeat_rounds")]
    out.append(f"{mark(rep_fail, sum(rep) >= rg['repeat_warn_total'])} 照講（和本場更早任一則相似度 ≥ "
               f"{REPEAT_RATIO}）：各場 {rep}" + (f"｜{'；'.join(where)}" if where else ""))
    ym = [s["youmen"] for s in sums]
    out.append(f"{mark(sum(ym) >= rg['youmen_fail_per5'] * scale, sum(ym) >= rg['youmen_warn_per5'] * scale)}"
               f" 「你們」（出現的輪數）：各場 {ym}，合計 {sum(ym)}（⚠️ ≥{rg['youmen_warn_per5'] * scale:g}、"
               f"❌ ≥{rg['youmen_fail_per5'] * scale:g}）")
    sc = [s.get("simplified_chars", 0) for s in sums]
    out.append(f"{mark(max(sc, default=0) >= rg['simplified_fail_session'], sum(sc) >= rg['simplified_warn_per5'] * scale)}"
               f" 簡體字：各場 {sc}")
    meds = [s["ttft_median_ms"] for s in sums if s.get("ttft_median_ms")]
    if meds:
        m = statistics.median(meds)
        out.append(f"{mark(m > rg['ttft_fail_ms'], m > rg['ttft_warn_ms'])} 一般輪 TTFT：各場中位數 {meds} ms"
                   f"（中位數 {m / 1000:.1f} 秒）")
    dt = [s["drop_ttft_ms"] for s in sums if s.get("drop_ttft_ms") is not None]
    if dt:
        ratios = [s["drop_ratio"] for s in sums if s.get("drop_ratio")]
        rmed = statistics.median(ratios) if ratios else None
        warn = statistics.median(dt) > rg["drop_warn_ms"] or (rmed is not None and rmed > rg["drop_ratio_warn"])
        out.append(f"{mark(max(dt) > rg['drop_fail_ms'], warn)} 丟批那輪 TTFT：各場 {dt} ms"
                   f"｜重算 {[s.get('drop_prompt_n') for s in sums]} tok"
                   + (f"｜÷一般輪 中位數 {rmed}" if rmed is not None else ""))
    else:
        out.append("❌ 丟批那輪沒有出現（劇本長度沒超過 Working Memory 上限？）——本項沒測到")
    miss = [f"第{s['session']}場 {s['p22_history_missing']}" for s in sums if s["p22_history_missing"]]
    out.append(f"{mark(bool(miss), False)} P22 歷史帶著情境：" + ("每輪都有" if not miss else "缺 " + "；".join(miss)))
    for q in (P22_NOW, P22_BEFORE):
        hit, m = p22_pool(sums, q)
        if m:
            fail = hit == 0 and m >= rg["p22_fail_min_n"]
            out.append(f"{mark(fail, hit / m <= rg['p22_warn_rate'])} P22「{q}」答到 {hit}/{m}"
                       f"（⚠️ ≤{rg['p22_warn_rate']:.0%}；❌ 樣本 ≥{rg['p22_fail_min_n']} 且 0 次"
                       + ("；樣本不足，不判 ❌" if hit == 0 and not fail else "") + "）")
    br = sum(s.get("branch_samples", 0) for s in sums)
    if br:
        out.append(f"   分岔重抽 {br} 次：「你們」{sum(s.get('branch_youmen', 0) for s in sums)}、"
                   f"照講 {sum(s.get('branch_repeat', 0) for s in sums)}、"
                   f"空或例外 {sum(s.get('branch_errors', 0) for s in sums)}")

    out.append("── 目標線（只看進度，不擋版本）──")
    for q, need in ((P22_NOW, TARGETS["p22_now"]), (P22_BEFORE, TARGETS["p22_before"])):
        hit, m = p22_pool(sums, q)
        if m:
            out.append(f"   P22「{q}」答到 {hit}/{m}＝{hit / m:.0%}（目標 {need:.0%}；關鍵字比對）")
    hit, m = p22_pool(sums, P22_GAME)
    if m:
        out.append(f"   （參考，不列目標）P22「{P22_GAME}」答 Minecraft {hit}/{m}：題目有兩個合理答案")
    out.append(f"   「你們」合計 {sum(ym)}（目標 {TARGETS['youmen']}）｜照講合計 {sum(rep)}（目標 {TARGETS['repeat']}）")
    return out


# ── 配對比較（待辦 C28）────────────────────────────────────────

def load_run(path: str) -> dict:
    """給資料夾或 summary.json；回傳 {root, sums, params(第一場), records(各場)}。"""
    root = os.path.dirname(path) if path.endswith(".json") else path
    with open(os.path.join(root, "summary.json"), encoding="utf-8") as f:
        sm = json.load(f)
    recs, params = [], {}
    for p in sorted(glob.glob(os.path.join(root, "s*", "result.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        recs.append(r)
        params = params or r.get("params") or {}
    return {"root": root, "sums": sm.get("sessions", []), "params": params, "records": recs}


def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = d
    return out


def paired_p22(a: dict, b: dict) -> dict:
    """兩次都給同一個 --seed-base 時：同一場、同一輪、同一次抽樣對齊，McNemar 精確檢定。"""
    out: dict = {}
    for ra, rb in zip(a["records"], b["records"]):
        ia = {r["label"]: r for r in ra.get("records", [])}
        for r2 in rb.get("records", []):
            r1 = ia.get(r2["label"])
            if not r1 or "p22_hit" not in r1 or "p22_hit" not in r2:
                continue
            s1 = [r1["p22_hit"]] + [x["flags"].get("p22_hit", False) for x in r1.get("branches") or []]
            s2 = [r2["p22_hit"]] + [x["flags"].get("p22_hit", False) for x in r2.get("branches") or []]
            c = out.setdefault(r2["input"], [0, 0])
            for x, y in zip(s1, s2):
                if x and not y:
                    c[0] += 1
                elif y and not x:
                    c[1] += 1
    return out


def compare(path_a: str, path_b: str) -> list[str]:
    a, b = load_run(path_a), load_run(path_b)
    sa, sb = a["sums"], b["sums"]
    out = [f"A（舊）：{a['root']}（{len(sa)} 場）", f"B（新）：{b['root']}（{len(sb)} 場）",
           "⚠️ 每場一次樣本：p ≥ 0.05 只代表「分不出來」，不代表「沒退步」。"]

    fa, fb = _flatten(a["params"]), _flatten(b["params"])
    skip = ("created", "time", "probe.thresholds", "probe.targets", "probe.regression")
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k) and not any(s in k for s in skip))
    out.append("── 參數差異 ──")
    out += [f"   {k}：{fa.get(k)!r} → {fb.get(k)!r}" for k in diff[:40]] or ["   （沒有差異，或其中一份沒有參數快照）"]
    if len(diff) > 40:
        out.append(f"   …另有 {len(diff) - 40} 項")

    out.append("── 延遲（各場中位數的中位數；比值 >1.2 ⚠️）──")
    for key, name in (("ttft_median_ms", "一般輪 TTFT"), ("drop_ttft_ms", "丟批那輪 TTFT"),
                      ("drop_prompt_n", "丟批那輪重算 token")):
        xa = [s[key] for s in sa if s.get(key) is not None]
        xb = [s[key] for s in sb if s.get(key) is not None]
        if xa and xb:
            ma, mb = statistics.median(xa), statistics.median(xb)
            ratio = mb / ma if ma else float("inf")
            out.append(f"{'⚠️' if ratio > 1.2 else '  '} {name}：{ma:g} → {mb:g}（×{ratio:.2f}）")

    out.append("── 次數（每輪出現率；Poisson 條件二項檢定）──")
    ra = sum(s.get("rounds", len(ROUNDS)) for s in sa)
    rb = sum(s.get("rounds", len(ROUNDS)) for s in sb)
    for key, old, name in (("youmen", None, "「你們」"), ("repeat", "repeat_prev", "照講"),
                           ("simplified_chars", None, "簡體字")):
        ka = sum(_get(s, key, old) for s in sa)
        kb = sum(_get(s, key, old) for s in sb)
        p = rate_test(ka, ra, kb, rb)
        unit = "字" if key == "simplified_chars" else "輪"
        out.append(f"{'⚠️' if p < 0.05 and kb / rb > ka / ra else '  '} {name}：{ka} {unit}／{ra} 輪 → "
                   f"{kb} {unit}／{rb} 輪（p={p:.3f}）")

    same_seed = (_flatten(a["params"]).get("probe.seed_base") is not None
                 and _flatten(a["params"]).get("probe.seed_base") == _flatten(b["params"]).get("probe.seed_base"))
    out.append("── P22 答到（含分岔重抽；Fisher 精確檢定）──")
    pairs = paired_p22(a, b) if same_seed else {}
    for q in (P22_NOW, P22_BEFORE, P22_GAME):
        ha, na = p22_pool(sa, q)
        hb, nb = p22_pool(sb, q)
        if not (na and nb):
            continue
        p = fisher_two_sided(ha, na - ha, hb, nb - hb)
        ref = q == P22_GAME   # 不列目標（見 TARGETS 註解），只當參考、不亮燈
        line = (f"{'⚠️' if p < 0.05 and hb / nb < ha / na and not ref else '  '} 「{q}」{ha}/{na} → {hb}/{nb}"
                f"（p={p:.3f}）" + ("〔參考：兩個合理答案〕" if ref else ""))
        if q in pairs:
            only_a, only_b = pairs[q]
            pm = binom_two_sided(only_b, only_a + only_b, 0.5)
            line += f"｜配對（同種子）：只有 A 答到 {only_a}、只有 B 答到 {only_b}（p={pm:.3f}）"
        out.append(line)
    if not same_seed:
        out.append("   （兩次沒用同一個 --seed-base：只做未配對的比較）")
    return out


# ── 收尾與主程式 ─────────────────────────────────────────────

def retire_probe_topics(root: str) -> dict:
    """本次探測各場副本上建出的主題全部停用（retired=1）。

    測試時的主題句不作為實際使用 ⇒ 跑完才停用、不在跑的時候關：
    跑的時候要量主題檢索與注入的效能；跑完停用，日後 --from-prev／--from 拿這份副本當來源時
    就撈不到（兩路檢索都經 TopicStore.latest()，只取 retired=0）。
    ⭐ 停用不刪：主題列與原句都留著，result.json 對得回去；要看內容時改回 0 即可。
    只動 results/ 底下本次的副本，正式記憶檔不在這裡。
    """
    out = {}
    for db in sorted(glob.glob(os.path.join(root, "s*", "memory.db"))):
        cx = sqlite3.connect(db)
        try:
            if cx.execute("SELECT 1 FROM sqlite_master WHERE name='topic'").fetchone() is None:
                out[os.path.basename(os.path.dirname(db))] = 0
                continue
            cx.execute("BEGIN IMMEDIATE")
            n = cx.execute("UPDATE topic SET retired = 1 WHERE retired = 0").rowcount
            cx.execute("COMMIT")
            out[os.path.basename(os.path.dirname(db))] = n
        except Exception as e:  # noqa: BLE001  停用失敗要大聲：那份副本之後會被當成來源撈到
            out[os.path.basename(os.path.dirname(db))] = f"❌ 失敗：{type(e).__name__}: {e}"
        finally:
            cx.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="AOFOS 對話探測")
    ap.add_argument("--sessions", type=int, default=None, help="連跑幾場（第 k 場用第 k−1 場的副本當來源）")
    src_g = ap.add_mutually_exclusive_group()
    src_g.add_argument("--from-prev", action="store_true", help="第一場來源＝最近一次探測最後一場的副本")
    src_g.add_argument("--from", dest="from_db", default=None, help="第一場來源＝指定的 DB 路徑")
    src_g.add_argument("--empty", action="store_true", help="第一場來源＝空庫")
    src_g.add_argument("--compare", nargs=2, metavar=("舊", "新"),
                       help="比兩次探測（資料夾或 summary.json），不跑對話")
    ap.add_argument("--v4", choices=("on", "off"), default=None,
                    help="只在副本上開關主題建立（不改 config）；不給＝照 config，--baseline 預設 on")
    ap.add_argument("--baseline", action="store_true",
                    help="P1 第 ③ 點基線：空庫、核對基線條件（不符即停）、預設連跑 5 場、P22 三題各多抽 4 次")
    ap.add_argument("--branch", type=int, default=None, help="指定輪次在同一上下文多抽幾次（不寫記憶）")
    ap.add_argument("--branch-rounds", choices=("p22", "all"), default="p22", help="分岔重抽哪些輪次")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="固定抽樣種子（第 i 輪第 j 次＝base＋i×100＋j）；配對比較時兩次給同一個值")
    args = ap.parse_args()

    if args.compare:
        for line in compare(*args.compare):
            print(line)
        return 0

    if args.baseline:
        if args.from_prev or args.from_db:
            print("❌ --baseline 固定從空庫開始，不能和 --from-prev／--from 一起用。")
            return 1
        bad = check_baseline_conditions()
        if bad:
            print("❌ 基線條件不符，不跑（改 config 或拿掉 --baseline）：\n  " + "\n  ".join(bad))
            return 1
        args.empty = True
        if args.v4 is None:
            args.v4 = "on"
        if args.branch is None:
            args.branch = BASELINE_BRANCH
    v4 = None if args.v4 is None else args.v4 == "on"
    n_sessions = args.sessions or (BASELINE_SESSIONS if args.baseline else 1)
    if n_sessions < 1 or (args.branch or 0) < 0:
        print("❌ --sessions 至少 1、--branch 不能是負的。")
        return 1
    opts = {"branch": args.branch or 0, "branch_rounds": branch_rounds_for(args.branch_rounds),
            "seed_base": args.seed_base}
    opts["params"] = {"branch": opts["branch"], "branch_rounds": args.branch_rounds,
                      "seed_base": args.seed_base}

    # 開跑前確認後端（待辦 C25）：沒開時每輪都會失敗，不要等跑完才發現
    err = check_backend()
    if err:
        print(f"❌ 後端連不上，不跑：{err}\n   先用 start/啟動推理後端.bat 開後端、等模型載入完再跑。")
        return 1

    from core.log_window import open_log_window
    from core.logger import redirect_log_dir, set_console_writer
    from core.memory.run_lock import RunLock, lock_path

    real_db = config.MEMORY_CONFIG["db_path"]
    if args.empty:
        src = None
    elif args.from_prev:
        src = latest_probe_db()
        if src is None:
            print(f"❌ --from-prev：{PROBE_RUNS_DIR} 底下找不到任何探測副本（舊紀錄搬過來了嗎？）。")
            return 1
    elif args.from_db:
        src = args.from_db
        if not os.path.exists(src):
            print(f"❌ --from：找不到 {src}")
            return 1
    else:
        src = real_db if os.path.exists(real_db) else None
        if src is None:
            print("⚠️ 找不到正式記憶檔，從空的記憶開始（撈不到任何主題）")

    lock = RunLock(lock_path(real_db))
    if not lock.acquire():
        print("❌ AOFOS 正在執行（或另一個探測在跑），先關掉再探測。")
        return 1
    from core.startup_backup import backup_items
    # 開跑前備一份 source（人格、規則）：這次探測用的是哪一版，日後比結果時查得到。失敗只警告。
    backup_items(config.BACKUP_CONFIG, config.PROJECT_ROOT, [("source", None)], "對話探測開跑")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = os.path.join(PROBE_RUNS_DIR, f"chat_probe_{stamp}")
    # 之後的 log 改寫進本次資料夾：探測流量不混進日常 log，開著的 AOFOS log 視窗也不會冒出探測的內容。
    log_file = redirect_log_dir(root)
    if open_log_window("AOFOS log｜對話探測", root):
        set_console_writer(None, config.LOG_CONFIG["dialog_level"])   # log 去另開的視窗，這裡只留摘要
        print(f"log 另開視窗即時顯示（檔案：{log_file}）")
    gap_min = PROBE_EPISODE_GAP_MIN if n_sessions > 1 else None
    s2t = make_s2t()
    if s2t is None:
        print("⚠️ 沒有 opencc：簡體字偵測略過")
    sums: list[dict] = []
    aborted = None
    try:
        for k in range(1, n_sessions + 1):
            if k > 1:
                wait = gap_min * 60 + 30
                print(f"\n…等 {wait} 秒再開下一場（切段門檻 {gap_min} 分鐘，讓兩場切成不同段）")
                time.sleep(wait)
            try:
                s, src = run_session(k, src, os.path.join(root, f"s{k}"), gap_min, v4, s2t, opts)
            except BackendDown as e:
                aborted = str(e)
                print(f"\n❌ 停止探測：{e}\n   後端多半掛了；這一場與之後的場次不算。")
                break
            sums.append(s)

        print("\n══ 摘要 ══")
        for s in sums:
            print(f"第{s['session']}場：TTFT 中位數 {s['ttft_median_ms']} ms（{s['ttft_range_ms']}）"
                  f"｜丟批 {s['drop_round']} TTFT {s['drop_ttft_ms']} ms、重算 {s['drop_prompt_n']} tok"
                  f"｜開場出現在 {s['opening_rounds'] or '無'}｜簡體字 {s['simplified_chars']}"
                  f"｜最大相似度 {s['max_sim']}"
                  f"｜主題注入 {s['topic_rounds']} 輪共 {s['topics_injected']} 件｜最大排隊 {s['max_queue_ms']} ms"
                  + (f"｜中途插話（{s['mid_cancel_round']}）排隊 {s['mid_cancel_queue_ms']} ms、"
                     f"TTFT {s['mid_cancel_ttft_ms']} ms" if s["mid_cancel_queue_ms"] is not None else "")
                  + (f"｜結尾插話排隊 {s['cancel_queue_ms']} ms" if s["cancel_queue_ms"] is not None else ""))
        for line in verdict(sums) if sums else ["❌ 沒有完成任何一場"]:
            print(line)
        return 1 if aborted else 0
    finally:
        os.makedirs(root, exist_ok=True)
        # 中途失敗也要停用（放 finally）：已跑完的那幾場副本一樣會被 --from-prev 撈到
        retired = retire_probe_topics(root)
        print(f"\n測試主題已停用（retired=1，只動本次副本）：{retired}")
        with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
            json.dump({"summary_version": SUMMARY_VERSION, "sessions": sums,
                       "verdict": verdict(sums) if sums else [], "aborted": aborted,
                       "options": opts["params"], "targets": TARGETS, "regression": REGRESSION,
                       "retired_topics": retired}, f, ensure_ascii=False, indent=2)
        print(f"\n總表：{os.path.join(root, 'summary.json')}")
        lock.release()
        # 跑完（含中途失敗）就備份探測結果，不等下次啟動 AOFOS。失敗只警告。
        backup_items(config.BACKUP_CONFIG, config.PROJECT_ROOT, [("reports", "chat_probe")], "對話探測結束")


if __name__ == "__main__":
    sys.exit(main())
