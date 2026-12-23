"""快取測試：施測時關掉提示詞快取，能不能讓同一題的輸出不受「前面跑過什麼」影響；代價多大。

為什麼有這支（〈現況-評測〉第五節第 8 點；261213-接手收尾-13、261213-接手收尾-14）
  b11541 上量到：送出內容與 prompt_tokens 完全相同的一題，後端快取狀態不同時貪婪回覆會分岔
  （剛開後端的 D1 ≠ 接在 F1 後的 D1）。未裁選項是施測時不沿用提示詞快取。這支把當時的手動步驟自動化，
  兩種條件各跑一次，並可選擇加跑完整題本量時間。

做法（全部經 tools/eval_runner.py run，走正式施測路徑；每次 run 各自開子行程、空記憶、/test on）
  1. 開快取：D1 → F1 → D1（三次 --only，後端不關）。
  2. 關快取：同樣三次，加 --no-cache（每個請求帶 cache_prompt=false，不改 config、不重開後端）。
  3. 比每個條件裡兩次 D1 的第一輪回覆是否逐字相同；印每次的 cache_n（沿用快取的 token 數）。
     關快取時 cache_n 應為 0；不是 0 就代表 cache_prompt=false 沒生效，結論不能用。
  4. --full：再各跑一次完整題本（開快取、關快取），比牆鐘時間、第一輪回覆有幾題相同。
  5. --repeat-full：只跑關快取的完整題本兩次、逐題逐輪比回覆（驗整份重現性）。
     批次放 results/eval/<日期>_關快取基線/，第一次＝關快取的新基線（2026-12-19 起擂台預設關快取）。

判讀
  · 關快取：兩次 D1 相同、cache_n 全 0 ⇒ 關快取能消除這種順序雜訊（n=1，只是一題）。
  · 開快取：兩次 D1 不同 ⇒ b13435 上同樣會分岔；相同 ⇒ 這次沒分岔（不代表不會，分岔只在候選機率很接近時發生）。
  · 時間代價看 --full 的牆鐘差。

用法（專案根目錄，推理後端先開著、AOFOS 關著）：
  python -m tools.cache_probe            只跑 D1／F1／D1 兩種條件（約幾分鐘）
  python -m tools.cache_probe --full     另加完整題本兩種條件（再多約半小時以上，未量）
  start\\快取測試.bat                     同第一行（雙擊用）
  start\\快取測試_含完整題本.bat           同第二行
  python -m tools.cache_probe --repeat-full   關快取完整題本跑兩次（約 26 分鐘）；start\\關快取基線.bat 同這行
結果：results/eval/快取測試_<時間>/ 底下是各次 eval_runner 的資料夾，摘要存 快取測試摘要.json。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import config

SEQUENCE = ("D1", "F1", "D1")


def eval_root(batch: str) -> str:
    return os.path.join(config.PROJECT_ROOT, config.RESULT_DIRS["eval"], batch)


def run_eval(batch: str, no_cache: bool, only: str | None) -> dict:
    """跑一次 eval_runner run，回傳 {ok, seconds, results（results.json 內容）, dir}。畫面照原樣輸出。"""
    cmd = [sys.executable, "-m", "tools.eval_runner", "run", "--batch", batch]
    if only:
        cmd += ["--only", only]
    if no_cache:
        cmd.append("--no-cache")
    tag = config.LLAMA_SERVER["alias"] + ("_nocache" if no_cache else "")
    time.sleep(1.1)   # eval_runner 的結果資料夾名只到秒：連跑時錯開，免得撞名
    before = set(glob.glob(os.path.join(eval_root(batch), f"eval_{tag}_*")))
    print(f"\n──── {'關快取' if no_cache else '開快取'}｜{only or '完整題本'} ────", flush=True)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=config.PROJECT_ROOT, env=dict(os.environ, PYTHONUTF8="1"))
    secs = round(time.monotonic() - t0, 1)
    new = sorted(set(glob.glob(os.path.join(eval_root(batch), f"eval_{tag}_*"))) - before)
    if p.returncode != 0 or len(new) != 1:
        return {"ok": False, "seconds": secs, "error": f"eval_runner 離開碼 {p.returncode}、新資料夾 {len(new)} 個"}
    with open(os.path.join(new[0], "results.json"), encoding="utf-8") as f:
        res = json.load(f)
    return {"ok": not res.get("failed"), "seconds": secs, "results": res, "dir": new[0],
            **({"error": f"有題目失敗：{res['failed']}"} if res.get("failed") else {})}


def first_turn(run: dict, q: str) -> dict:
    t = run["results"]["results"][q]["turns"][0]
    tm = t.get("timings") or {}
    return {"reply": t["reply"], "prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
            "cache_n": tm.get("cache_n"), "prompt_n": tm.get("prompt_n")}


def repeat_full() -> int:
    """關快取的完整題本跑兩次，逐題逐輪比回覆與 prompt_tokens。第一次＝新基線。"""
    batch = f"{datetime.now():%Y-%m-%d}_關快取基線"
    runs, problems = [], []
    for i in (1, 2):
        r = run_eval(batch, True, None)
        if not r["ok"]:
            problems.append(f"第 {i} 次：{r['error']}")
            break
        runs.append(r)
    out: dict = {"batch": batch, "problems": problems, "dirs": [r["dir"] for r in runs],
                 "seconds": [r["seconds"] for r in runs]}
    if len(runs) == 2:
        a, b = (r["results"] for r in runs)
        diff_q, n_turns, same_turns = [], 0, 0
        for q in a["order"]:
            ta, tb = a["results"][q]["turns"], b["results"][q]["turns"]
            first_bad = next((i for i, (x, y) in enumerate(zip(ta, tb), 1)
                              if x["reply"] != y["reply"] or x["prompt_tokens"] != y["prompt_tokens"]), None)
            n_turns += len(ta)
            same_turns += sum(x["reply"] == y["reply"] for x, y in zip(ta, tb))
            if first_bad is not None or len(ta) != len(tb):
                diff_q.append(f"{q}（第 {first_bad} 輪起不同）")
        out.update({"questions_same": f"{len(a['order']) - len(diff_q)}/{len(a['order'])}",
                    "turns_same": f"{same_turns}/{n_turns}", "differ": diff_q,
                    "cache_n_nonzero": [f"{q} 第{i}輪" for r in (a, b) for q in r["order"]
                                        for i, t in enumerate(r["results"][q]["turns"], 1)
                                        if ((t.get("timings") or {}).get("cache_n") or 0) != 0]})
    os.makedirs(eval_root(batch), exist_ok=True)
    path = os.path.join(eval_root(batch), "重現性摘要.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n══ 關快取基線：重現性摘要 ══")
    if "questions_same" in out:
        print(f"兩次逐題相同 {out['questions_same']}（逐輪 {out['turns_same']}）｜各 {out['seconds']} 秒")
        for d in out["differ"]:
            print(f"   ❌ {d}")
        if out["cache_n_nonzero"]:
            print(f"⚠️ 有 {len(out['cache_n_nonzero'])} 輪 cache_n 不是 0（關快取沒生效）：{out['cache_n_nonzero'][:5]}")
        print(f"新基線（第 1 次）：{out['dirs'][0]}")
    for pr in problems:
        print(f"❌ {pr}")
    print(f"摘要：{path}")
    return 1 if problems or out.get("differ") or out.get("cache_n_nonzero") else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="快取測試（〈現況-評測〉第五節第 8 點）")
    ap.add_argument("--full", action="store_true", help="另加完整題本兩種條件，比時間")
    ap.add_argument("--repeat-full", action="store_true",
                    help="只跑關快取的完整題本兩次、逐輪比回覆（新基線＋整份重現性）")
    args = ap.parse_args()
    if args.repeat_full:
        return repeat_full()
    batch = f"快取測試_{datetime.now():%Y%m%d_%H%M%S}"
    summary: dict = {"batch": batch, "sequence": {}, "full": None, "problems": []}
    try:
        for no_cache in (False, True):
            cond = "關快取" if no_cache else "開快取"
            rows = []
            for q in SEQUENCE:
                r = run_eval(batch, no_cache, q)
                if not r["ok"]:
                    summary["problems"].append(f"{cond} {q}：{r['error']}")
                    raise RuntimeError(summary["problems"][-1])
                rows.append({"q": q, "seconds": r["seconds"], **first_turn(r, q)})
            d1a, d1b = rows[0], rows[2]
            summary["sequence"][cond] = {
                "runs": rows, "d1_same": d1a["reply"] == d1b["reply"],
                "cache_n": [x["cache_n"] for x in rows],
            }
        if args.full:
            full = {}
            for no_cache in (False, True):
                cond = "關快取" if no_cache else "開快取"
                r = run_eval(batch, no_cache, None)
                if not r["ok"]:
                    summary["problems"].append(f"{cond} 完整題本：{r['error']}")
                    raise RuntimeError(summary["problems"][-1])
                full[cond] = r
            a, b = full["開快取"], full["關快取"]
            qs = a["results"]["order"]
            same = [q for q in qs if first_turn(a, q)["reply"] == first_turn(b, q)["reply"]]

            def prompt_n_total(run: dict) -> int:
                return sum((t.get("timings") or {}).get("prompt_n") or 0
                           for q in qs for t in run["results"]["results"][q]["turns"])
            summary["full"] = {"seconds": {"開快取": a["seconds"], "關快取": b["seconds"]},
                               "prompt_n_total": {"開快取": prompt_n_total(a), "關快取": prompt_n_total(b)},
                               "first_turn_same": f"{len(same)}/{len(qs)}", "dirs": {"開快取": a["dir"], "關快取": b["dir"]}}
    except Exception as e:  # noqa: BLE001  任何一步失敗就停，已跑完的照樣印、照樣存
        if not summary["problems"]:
            summary["problems"].append(f"{type(e).__name__}: {e}")
    finally:
        os.makedirs(eval_root(batch), exist_ok=True)
        path = os.path.join(eval_root(batch), "快取測試摘要.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("\n══ 快取測試摘要 ══")
        for cond, s in summary["sequence"].items():
            print(f"{cond}：兩次 D1 {'✅ 逐字相同' if s['d1_same'] else '❌ 不同'}｜cache_n（D1、F1、D1）＝{s['cache_n']}")
            for x in s["runs"]:
                print(f"   {x['q']}：completion {x['completion_tokens']} tok｜重算 {x['prompt_n']}／沿用 {x['cache_n']}"
                      f"｜{x['seconds']} 秒｜{(x['reply'] or '（空）')[:40]}")
        off = summary["sequence"].get("關快取")
        if off and any(c not in (0, None) for c in off["cache_n"]):
            print("⚠️ 關快取那組 cache_n 不是 0：cache_prompt=false 沒生效，關快取的結論不能用。")
        if off and any(c is None for c in off["cache_n"]):
            print("⚠️ 有幾次後端沒回報 cache_n，無法確認關快取有沒有生效。")
        if summary["full"]:
            fu = summary["full"]
            print(f"完整題本：開快取 {fu['seconds']['開快取']} 秒、關快取 {fu['seconds']['關快取']} 秒"
                  f"｜重算 token 合計 {fu['prompt_n_total']['開快取']} 對 {fu['prompt_n_total']['關快取']}"
                  f"｜第一輪回覆相同 {fu['first_turn_same']}")
        for pr in summary["problems"]:
            print(f"❌ {pr}")
        print(f"\n摘要：{path}")
    return 1 if summary["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
