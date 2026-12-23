"""照抄探測：連續送兩句意思相近的話，看第二句的回覆會不會照抄第一句的回覆；比較 frequency_penalty 0.0／0.4。

為什麼有這支（待辦 C1 第①點）
  2026-08 日常模式出現過兩次「第二句回覆和第一句逐字相同」（〈日誌-對話核心〉260928-人格-13 的 log ①②），
  當時的候選解釋是日常 frequency_penalty＝0.0（評測用 0.4，那一輪零次）。12-18 對話探測基線 115 輪照講 0，
  劇本裡沒有「連續兩句近似」的場景，量不到這個假說，所以另寫這支。

做法
  · 每一次（trial）：暫存空記憶庫＋全新 Working Memory，走正式路徑（Pipeline.handle_turn）送兩句。
  · 日常取樣參數（不是 /test on），只換 frequency_penalty；在同一個行程裡改 LLMClient 的屬性，
    不改 config、不重開後端（它是每個請求自己帶的取樣參數）。
  · 配對：同一組句子、同一個重複序號，0.0 與 0.4 用同一組種子，緊接著跑；先後順序每次輪流，
    讓後端快取狀態造成的雜訊（261213-接手收尾-14）平均落在兩邊。
  · 照抄：第二句回覆與第一句回覆逐字相同，或相似度 ≥ chat_probe.REPEAT_RATIO（兩句都不短於
    REPEAT_MIN_CHARS）。相似度數值每次都落檔。

判讀
  · 0.0 下照抄 0 次：現象在現任模型＋現行送法下已不出現 ⇒ C1 第①點可結案。
  · 有照抄：看配對結果（只有一邊照抄的次數，McNemar 精確檢定）。照抄本來就少時，20 次只分得出大差異。

🔴 不碰正式記憶檔：每次用 results/chat_probe/repeat_probe_<時間>/t<序號>/ 底下的暫存空庫。
🔴 拿 AOFOS 的執行鎖：AOFOS 開著就不跑（會搶同一個推理槽）。開跑前確認後端連得上；連續呼叫失敗就停。
⚠️ 主題建立在暫存庫上關閉（v4_enabled=False，不改 config）：只測對話本身，不讓背景判斷搶推理槽。

用法（專案根目錄，推理後端先開著、AOFOS 關著）：
  python -m tools.repeat_probe                 預設：4 組句子 × 每組 5 次 × 兩個條件（40 次、80 輪）
  python -m tools.repeat_probe --reps 10       每組每條件 10 次
  python -m tools.repeat_probe --seed-base 3000
  start\\照抄探測.bat                           同第一行（雙擊用）
結果放 results/chat_probe/repeat_probe_<時間>/（跟對話探測同一個結果資料夾，一起備份）：
  result.json（每次的兩句回覆、相似度、token、快取數）、summary.json（兩條件的次數與檢定）。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime

import config
from tools.chat_probe import (PROBE_RUNS_DIR, REPEAT_MIN_CHARS, REPEAT_RATIO, binom_two_sided, call_fields,
                              check_backend, run_params, similarity)

# 句子：前兩組是 2026-08-23 日常 log 真的照抄出來的原句（〈日誌-對話核心〉260928-人格-13，
# 方括號是邪狼當時標示朋友發言的寫法，照原樣保留）；後兩組是 Claude 2026-12-19 補的近似句。
PAIRS: list[tuple[str, str]] = [
    ("在嗎?", "來看你一下"),
    ("[嗨，奧狐。我朋友有問題想問妳]", "[第一次跟妳聊天，我好奇一件事，想問問你。]"),
    ("我回來了", "剛到家，來找妳聊聊"),
    ("妳在幹嘛", "在忙什麼呀"),
]
CONDITIONS = (0.0, 0.4)          # frequency_penalty：日常現值、評測值
DEFAULT_REPS = 5
DEFAULT_SEED_BASE = 2000         # 種子＝base＋組×1000＋次×10＋輪（輪 0／1）；兩個條件同一組種子
ABORT_AFTER_ERRORS = 3           # 連續幾次（trial）有呼叫失敗就停


def is_copy(a: str, b: str) -> tuple[bool, float]:
    """回傳（算不算照抄, 相似度）。逐字相同不管長短都算；近似要兩句都不短於 REPEAT_MIN_CHARS。"""
    sim = round(similarity(a, b), 3) if a and b else 0.0
    if a and a == b:
        return True, sim
    return (sim >= REPEAT_RATIO and len(a) >= REPEAT_MIN_CHARS and len(b) >= REPEAT_MIN_CHARS), sim


def run_trial(llm, persona, work: str, pair: tuple[str, str], fp: float, seed0: int) -> dict:
    """一次：暫存空庫、全新 Working Memory，送兩句。回傳本次紀錄（失敗的輪記在 error）。"""
    from core.agent.events import UTTERANCE, Event
    from core.agent.pipeline import Pipeline
    from core.memory.manager import MemoryManager

    os.makedirs(work, exist_ok=True)
    rec: dict = {"pair": list(pair), "frequency_penalty": fp, "seeds": [seed0, seed0 + 1], "turns": []}
    memory = None
    try:
        memory = MemoryManager(llm, db_path=os.path.join(work, "memory.db"),
                               test_db_path=os.path.join(work, "memory_test.db"),
                               cfg_override={"v4_enabled": False})
        pipeline = Pipeline(llm, persona, memory)
        llm.frequency_penalty = fp
        for i, text in enumerate(pair):
            llm.seed = seed0 + i
            before = llm.last_call
            res = pipeline.handle_turn(Event("user_text", UTTERANCE, text))
            pipeline.finalize_turn()
            call = llm.last_call if llm.last_call is not before else None
            turn = {"input": text, "reply": res.reply}
            if call is None:
                turn["error"] = "本輪沒有呼叫 LLM"
            else:
                turn.update(call_fields(call))
                u = call.get("usage") or {}
                turn["prompt_tokens"], turn["completion_tokens"] = u.get("prompt_tokens"), u.get("completion_tokens")
                # 送出當下的屬性值（LLMClient.chat 每次從這個屬性取值送出；last_call 不記取樣參數）
                turn["sent_frequency_penalty"] = llm.frequency_penalty
            rec["turns"].append(turn)
    except Exception as e:  # noqa: BLE001  一次失敗不中斷整批，但要記下、摘要裡大聲列出
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        if memory is not None:
            try:
                memory.close()
            except Exception as e:  # noqa: BLE001
                rec["error"] = (rec.get("error") or "") + f"｜收尾失敗：{type(e).__name__}: {e}"
    errs = [t.get("error") for t in rec["turns"] if t.get("error")]
    if errs and not rec.get("error"):
        rec["error"] = "；".join(errs)
    if not rec.get("error") and len(rec["turns"]) == 2:
        a, b = rec["turns"][0]["reply"] or "", rec["turns"][1]["reply"] or ""
        rec["copy"], rec["sim"] = is_copy(a, b)
    return rec


def summarize(trials: list[dict], reps: int) -> dict:
    """兩條件各自的照抄次數＋配對（同組同次）只有一邊照抄的次數與 McNemar 精確檢定。"""
    ok = [t for t in trials if "copy" in t]
    by = {fp: [t for t in ok if t["frequency_penalty"] == fp] for fp in CONDITIONS}
    out: dict = {"conditions": {}, "errors": len(trials) - len(ok)}
    for fp, ts in by.items():
        sims = [t["sim"] for t in ts]
        out["conditions"][str(fp)] = {
            "n": len(ts), "copies": sum(t["copy"] for t in ts),
            "exact_same": sum(1 for t in ts if t["turns"][0]["reply"] == t["turns"][1]["reply"]),
            "sim_median": round(statistics.median(sims), 3) if sims else None,
            "sim_max": max(sims) if sims else None,
        }
    key = {(t["pair_idx"], t["rep"], t["frequency_penalty"]): t for t in ok}
    only_a = only_b = both = pairs_n = 0
    a_fp, b_fp = CONDITIONS
    for p in range(len(PAIRS)):
        for r in range(reps):
            ta, tb = key.get((p, r, a_fp)), key.get((p, r, b_fp))
            if ta is None or tb is None:
                continue
            pairs_n += 1
            both += ta["copy"] and tb["copy"]
            only_a += ta["copy"] and not tb["copy"]
            only_b += tb["copy"] and not ta["copy"]
    out["paired"] = {"n": pairs_n, "both": both, f"only_{a_fp}": only_a, f"only_{b_fp}": only_b,
                     "mcnemar_p": round(binom_two_sided(only_b, only_a + only_b, 0.5), 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="照抄探測（待辦 C1 第①點）")
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help=f"每組每條件幾次（預設 {DEFAULT_REPS}）")
    ap.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE, help=f"種子起點（預設 {DEFAULT_SEED_BASE}）")
    args = ap.parse_args()
    if args.reps < 1:
        print("❌ --reps 至少 1。")
        return 1

    err = check_backend()
    if err:
        print(f"❌ 後端連不上，不跑：{err}\n   先用 start/啟動推理後端.bat 開後端、等模型載入完再跑。")
        return 1

    from core.llm_client import LLMClient
    from core.log_window import open_log_window
    from core.logger import redirect_log_dir, set_console_writer
    from core.memory.run_lock import RunLock, lock_path
    from core.persona import Persona
    from core.startup_backup import backup_items

    lock = RunLock(lock_path(config.MEMORY_CONFIG["db_path"]))
    if not lock.acquire():
        print("❌ AOFOS 正在執行（或另一個探測在跑），先關掉再探測。")
        return 1
    backup_items(config.BACKUP_CONFIG, config.PROJECT_ROOT, [("source", None)], "照抄探測開跑")
    root = os.path.join(PROBE_RUNS_DIR, f"repeat_probe_{datetime.now():%Y%m%d_%H%M%S}")
    log_file = redirect_log_dir(root)
    if open_log_window("AOFOS log｜照抄探測", root):
        set_console_writer(None, config.LOG_CONFIG["dialog_level"])
        print(f"log 另開視窗即時顯示（檔案：{log_file}）")

    trials: list[dict] = []
    aborted = None
    params: dict = {}
    total = len(PAIRS) * args.reps * len(CONDITIONS)
    try:
        llm = LLMClient()
        persona = Persona()
        daily_fp = llm.frequency_penalty
        params = run_params(persona, llm, None, False, {
            "tool": "repeat_probe", "conditions_frequency_penalty": list(CONDITIONS),
            "config_frequency_penalty": daily_fp, "reps": args.reps, "seed_base": args.seed_base,
            "pairs": PAIRS})
        if llm.test_mode:
            raise RuntimeError("LLMClient 在測試模式（config.TEST_MODE=True？）：本工具要日常取樣參數")
        print(f"日常參數：temperature={llm.temperature} top_k/min_p 見 log｜config 的 frequency_penalty={daily_fp}"
              f"｜共 {total} 次（{len(PAIRS)} 組 × {args.reps} 次 × {len(CONDITIONS)} 條件）")
        n, bad_streak = 0, 0
        for p, pair in enumerate(PAIRS):
            for r in range(args.reps):
                seed0 = args.seed_base + p * 1000 + r * 10
                order = CONDITIONS if r % 2 == 0 else tuple(reversed(CONDITIONS))
                for fp in order:
                    n += 1
                    t = run_trial(llm, persona, os.path.join(root, f"t{n:03d}"), pair, fp, seed0)
                    t.update({"n": n, "pair_idx": p, "rep": r, "order": list(order)})
                    trials.append(t)
                    if "copy" in t:
                        bad_streak = 0
                        a, b = t["turns"][0]["reply"], t["turns"][1]["reply"]
                        print(f"[{n}/{total}] 組{p + 1} 第{r + 1}次 fp={fp}｜相似度 {t['sim']}"
                              f"{'｜⚠️ 照抄' if t['copy'] else ''}\n    1：{a[:60]}\n    2：{b[:60]}")
                    else:
                        bad_streak += 1
                        print(f"[{n}/{total}] 組{p + 1} 第{r + 1}次 fp={fp}｜❌ 失敗：{t.get('error')}")
                        if bad_streak >= ABORT_AFTER_ERRORS:
                            raise RuntimeError(f"連續 {bad_streak} 次失敗，後端多半掛了")
    except Exception as e:  # noqa: BLE001
        aborted = f"{type(e).__name__}: {e}"
        print(f"\n❌ 停止：{aborted}")
    finally:
        try:
            summary = summarize(trials, args.reps)
            summary.update({"aborted": aborted, "params": params})
            os.makedirs(root, exist_ok=True)
            with open(os.path.join(root, "result.json"), "w", encoding="utf-8") as f:
                json.dump(trials, f, ensure_ascii=False, indent=2)
            with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print("\n══ 摘要 ══")
            for fp, c in summary["conditions"].items():
                print(f"frequency_penalty={fp}：照抄 {c['copies']}/{c['n']}（逐字相同 {c['exact_same']}）"
                      f"｜相似度中位數 {c['sim_median']}、最大 {c['sim_max']}")
            pr = summary["paired"]
            print(f"配對 {pr['n']} 組：兩邊都照抄 {pr['both']}｜只有 0.0 照抄 {pr['only_0.0']}"
                  f"｜只有 0.4 照抄 {pr['only_0.4']}｜McNemar p={pr['mcnemar_p']}")
            if summary["errors"]:
                print(f"❌ 有 {summary['errors']} 次失敗，不算進上面的次數（細節看 result.json）")
            if summary["conditions"][str(CONDITIONS[0])]["n"] and not summary["conditions"][str(CONDITIONS[0])]["copies"]:
                print("→ 0.0 下沒有照抄：現象在現任模型＋現行送法下沒有重現。")
            print(f"\n結果：{root}")
        finally:
            lock.release()
            backup_items(config.BACKUP_CONFIG, config.PROJECT_ROOT, [("reports", "chat_probe")], "照抄探測結束")
    return 1 if aborted or any("copy" not in t for t in trials) else 0


if __name__ == "__main__":
    sys.exit(main())
