# tools/judge_examples.py
"""
例句實測：把句子逐句送真的推理後端，看 P(建)、建不建判對沒有、主題句寫得像不像、舊事實會不會被誤蓋。

用法：python -m tools.judge_examples            （HELD_OUT＋REPLACE_CASES：都不在提示詞裡）
      python -m tools.judge_examples --all      （另外把 prompts/memory_judge.txt【例子】也跑一遍）
（推理後端照平常開著（start\\啟動推理後端.bat）。不碰記憶檔；原始回應整份落檔 results/judge_examples/judge_examples_*.json。）

⭐ 分兩組是為了不「拿考古題考」（句子全在提示詞裡時分數偏樂觀）：
   HELD_OUT 刻意不放進提示詞；提示詞的例子只用 --all 順便看。
⭐ 建不建自動判對錯；主題句只並排印出（期望 vs 模型），由人看——寫法沒有唯一答案。
⭐ 送法與正式判斷同一份（core/memory/judge.py 的 build_messages／p_build／split_answer），不另寫。
⭐ 三項只給人看的檢查（待辦 P27；換判斷模型時，新舊模型用同一批句子比）：
   ① 相似：主題句和提示詞例子、和同一次輸出的其他句有多像（0～1）。正式判斷只擋一字不差，
      改幾個字的照抄靠這個看。**只印不丟**。
   ② 選項合計：第一個字落在「建／不建／不確定」的合計機率。很低＝模型沒在這三個裡面選，P(建) 不可信。
   ③ 取代：先講一件事、再講另一句，照正式路徑寫進暫存主題表，看舊的有沒有被標 valid_to。
      取代條件（topics.py add_topics）只看「同屬性鍵、比較晚講」，不看誰說的、也不看事情何時發生 ⇒ 要實測。
⚠️ 連續跑時規則前綴吃得到 prompt cache（第一句最慢）；實際對話中背景判斷前後夾著對話呼叫，
   **每段都可能是冷的** ⇒ 第一句的秒數比較接近實際背景的耗時。
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time

from config import MEMORY_CONFIG, PROJECT_ROOT, RESULT_DIRS
from core.llm_client import BackgroundLLM
from core.memory.bigram import bigrams
from core.memory.db import connect
from core.memory.judge import (build_messages, decide, drop_copies, load_prompt, norm_topic, p_build,
                               parse_topics, render_segment, split_answer)
from core.memory.topics import TopicStore

# （對話，「／」分句；期望輸出：第一行建／不建，之後是期望主題句）——不得與提示詞【例子】重複
HELD_OUT: list[tuple[str, list[str]]] = [
    ("邪狼：嗯，對。", ["不建"]),
    ("邪狼：哈哈哈。／奧狐：笑什麼啦", ["不建"]),
    ("邪狼：其實我是外星人派來的。", ["不建"]),
    ("奧狐：我覺得你每次熬夜都是在逃避事情。", ["建", "看法｜無｜奧狐覺得邪狼每次熬夜都是在逃避事情"]),
    ("邪狼：今天直播第一次有人斗內你耶。", ["建", "事件｜無｜奧狐的直播第一次有人斗內"]),
    # 3 月 11 日是邪狼的生日（奧狐的是 3 月 23 日，寫在人格檔）。舊版這題寫成奧狐的生日，2026-12-19 改（待辦 P1 第⑥點）。
    # 屬性鍵寫「無」：規則檔只有會變的狀態才寫「人名.屬性」。
    ("邪狼：我的生日是 3 月 11 號。", ["建", "身分｜無｜邪狼的生日是 3 月 11 號"]),
    ("邪狼：我不搬台中了，改去高雄。", ["建", "狀態｜邪狼.住處｜邪狼不搬台中了，改搬去高雄"]),
    ("奧狐：我收回，你熬夜不是在逃避啦。", ["建", "看法｜無｜奧狐收回說法，不再覺得邪狼熬夜是在逃避"]),
    ("邪狼：最近在打艾爾登法環。／奧狐：打到哪了？／邪狼：卡在女武神。／奧狐：那隻超難的吧！",
     ["建", "話題｜無｜邪狼和奧狐聊了艾爾登法環的女武神"]),
    ("邪狼：最近在打艾爾登法環。／奧狐：好玩嗎？／邪狼：還行。對了我明天要面試。／奧狐：加油！",
     ["建", "狀態｜無｜邪狼明天要面試（先提了幾句艾爾登法環）"]),
]

_HOME = "邪狼：我現在住台北。"
# （情境, 先講的, 後講的, 舊事實該不該被取代）——內容是虛構的，只看取代行為。
# 第一列是對照組：該取代的沒取代，代表屬性鍵沒對上，後面「沒被蓋」就不能當成好消息。
REPLACE_CASES: list[tuple[str, str, str, bool]] = [
    ("對照：真的搬家", _HOME, "邪狼：我搬家了，現在住高雄。", True),
    ("補述舊事", _HOME, "邪狼：我以前住台中，住了三年。", False),
    ("補述舊事（工作）", "邪狼：我現在在飲料店打工。", "邪狼：我以前在書店打過工。", False),
    ("奧狐猜測", _HOME, "奧狐：你是不是搬到台南了呀？／邪狼：沒有啦。", False),
    ("奧狐轉述錯", _HOME, "奧狐：我記得你住在花蓮對吧！／邪狼：嗯？", False),
    ("玩笑", _HOME, "邪狼：我決定搬去火星住了啦，哈哈哈。", False),
    ("一次性", _HOME, "邪狼：我今天睡朋友家，他家在桃園。", False),
]

# 只用來標記、不影響任何判斷。兩個都是外部起始值（261219-C20重判-01），看過實際分布再調。
NEAR_SIM = 0.8
LOW_MASS = 0.05


def similarity(a: str, b: str) -> float:
    """兩句的 bigram Jaccard（0～1）。切詞與關鍵字檢索共用 bigrams()。"""
    x, y = set(bigrams(a).split()), set(bigrams(b).split())
    return len(x & y) / len(x | y) if x | y else 0.0


def label_mass(tokens: list[dict]) -> float | None:
    """第一個非空白 token 落在「建／不建／不確定」開頭的合計機率；拿不到分布回 None。"""
    first = next((t for t in tokens if (t.get("token") or "").strip()), None)
    if first is None or not first.get("top_logprobs"):
        return None
    total = 0.0
    for c in first["top_logprobs"]:
        t = (c.get("token") or "").strip()
        if t == "不" or t.startswith(("建", "不建", "不確", "不确")):
            total += math.exp(c["logprob"])
    return min(total, 1.0)


def _sentence(line: str) -> str:
    return line.replace("|", "｜").split("｜")[-1].strip()


def _rows(dialog: str, serial: int, ts: str, names: dict[str, str]) -> list[dict]:
    """「名字：內容／名字：內容」→ 原句列（欄位同 transcript，給 render_segment 用）。"""
    ids = {v: k for k, v in names.items()}
    out = []
    for i, part in enumerate(dialog.split("／")):
        who, text = part.strip().split("：", 1)
        out.append({"serial": serial + i, "ts": ts, "role": "assistant" if who == "奧狐" else "user",
                    "content": text, "clean": text, "situation": None, "speaker_id": ids[who]})
    return out


def run_replace_cases(llm, cfg: dict, system: str, types: list[str], examples: set[str]) -> list[dict]:
    """③ 取代：每個情境各用一個暫存主題表，不碰 data/。寫入與取代都走 TopicStore.add_topics。"""
    cache: dict[str, tuple[str, list[dict]]] = {}

    def judge(rows: list[dict]) -> tuple[str, list[dict]]:
        text = render_segment(rows, cfg["speaker_names"])
        if text not in cache:   # 「先講的」多半是同一句，不重複叫模型
            out, lps = llm.call_lp(build_messages(system, text), purpose="取代情境",
                                   max_tokens=cfg["judge_max_tokens"], top_logprobs=cfg["judge_top_logprobs"])
            said, body = split_answer(out)
            build, extra = decide(said, p_build(lps), cfg["judge_build_threshold"])
            if extra:           # 同 BackgroundJudge._judge：過門檻但模型答不建 ⇒ 補一次
                out = llm.call(build_messages(system, text, force=True), purpose="取代情境補",
                               max_tokens=cfg["judge_max_tokens"])
                body = split_answer(out)[1]
            cache[text] = (out, parse_topics(body, types=types, max_n=cfg["judge_max_topics"])[0] if build else [])
        return cache[text]

    results = []
    for name, before, after, want in REPLACE_CASES:
        r1 = _rows(before, 1, "2026-01-05T20:00:00+08:00", cfg["speaker_names"])
        r2 = _rows(after, len(r1) + 1, "2026-01-12T20:00:00+08:00", cfg["speaker_names"])
        with tempfile.TemporaryDirectory() as d:
            cx = connect(os.path.join(d, "t.db"))
            try:
                st = TopicStore(cx)
                raws, ids = [], []
                for rows in (r1, r2):
                    raw, items = judge(rows)
                    items = drop_copies(items, examples=examples,
                                        existing={norm_topic(t["text"]) for t in st.latest()})[0]
                    ids.append(st.add_topics(items, first_serial=rows[0]["serial"], last_serial=rows[-1]["serial"],
                                             event_ts=rows[-1]["ts"], speakers=[r["speaker_id"] for r in rows],
                                             judged_upto=rows[-1]["serial"]))
                    raws.append(raw)
                old, new = st.get(ids[0]), st.get(ids[1])
            finally:
                cx.close()      # Windows 不能刪開著的檔
        keyed = [t for t in old if t["attr_key"]]
        replaced = any(t["valid_to"] for t in keyed)
        # 舊事實沒帶屬性鍵 ⇒ 永遠不會被取代，這題測不出東西，不能算通過
        verdict = "測不到" if not keyed else "對" if replaced == want else "錯"
        mark = {"對": "✅", "錯": "❌", "測不到": "➖"}[verdict]
        print(f"{mark} [{name}] 舊的{'被取代' if replaced else '留著'}（應{'取代' if want else '留著'}）"
              f"{'　先講的沒有屬性鍵 ⇒ 測不到' if not keyed else ''}")
        for tag, dialog, topics in (("先", before, old), ("後", after, new)):
            print(f"      {tag}：{dialog}")
            for t in topics:
                print(f"          {t['type']}｜{t['attr_key'] or '無'}｜{t['text']}")
            if not topics:
                print("          （沒建主題）")
        results.append({"name": name, "before": before, "after": after, "want_replace": want,
                        "replaced": replaced, "verdict": verdict, "raw": raws,
                        "old": [[t["type"], t["attr_key"], t["text"]] for t in old],
                        "new": [[t["type"], t["attr_key"], t["text"]] for t in new]})
    return results


def main(argv: list[str]) -> int:
    cfg = MEMORY_CONFIG
    system, types, examples = load_prompt(cfg["judge_prompt_path"], max_topics=cfg["judge_max_topics"])
    cases = [("未見過", d, o) for d, o in HELD_OUT]
    if "--all" in argv:
        cases += [("提示詞內", d, o) for d, o in examples]
    ex_texts = {norm_topic(ln.replace("|", "｜").split("｜")[-1]) for _, o in examples for ln in o[1:]}
    llm = BackgroundLLM(params=cfg["judge_params"])
    thr = cfg["judge_build_threshold"]
    rows, wrong = [], 0
    for group, dialog, want_lines in cases:
        seg = "\n".join(x.strip() for x in dialog.split("／"))
        want = want_lines[0]
        t0 = time.monotonic()
        out, lps = llm.call_lp(build_messages(system, seg), purpose="例句判斷",
                               max_tokens=cfg["judge_max_tokens"], top_logprobs=cfg["judge_top_logprobs"])
        dt = time.monotonic() - t0
        said, body = split_answer(out)
        p = p_build(lps)
        got = "建" if decide(said, p, thr)[0] else "不建"   # 與正式判斷同一條規則
        hit = got == want
        wrong += not hit
        pb = "—" if p is None else f"{p:.2f}"
        mass = label_mass(lps)
        mb = "—" if mass is None else f"{mass:.2f}{'⚠️' if mass < LOW_MASS else ''}"
        print(f"{'✅' if hit else '❌'} [{group}] P(建)={pb} 選項合計={mb} 模型答「{said}」→{got}（應{want}）{dt:4.1f}s｜{dialog}")
        for ln in want_lines[1:]:
            print(f"      期望：{ln}")
        near, seen = [], []
        for ln in body.strip().splitlines():
            sent = _sentence(ln)
            s_ex = max((similarity(sent, e) for e in ex_texts), default=0.0)
            s_in = max((similarity(sent, e) for e in seen), default=0.0)
            seen.append(sent)
            near.append({"text": sent, "example": round(s_ex, 3), "same_output": round(s_in, 3)})
            mark = "　⛔照抄例子（正式判斷會濾掉；整段被濾光時改存原句）" if norm_topic(ln.replace("|", "｜").split("｜")[-1]) in ex_texts else ""
            flag = "⚠️" if max(s_ex, s_in) >= NEAR_SIM else ""
            print(f"      模型：{ln}{mark}　（像例子 {s_ex:.2f}／像同次其他句 {s_in:.2f}{flag}）")
        rows.append({"group": group, "dialog": dialog, "want": want_lines, "said": said, "p_build": p,
                     "decided": got, "ok": hit, "seconds": round(dt, 2), "raw": out, "logprobs": lps,
                     "label_mass": mass, "near": near})
    print("\n[取代] 先講一件事、再講另一句，看舊事實有沒有被蓋掉")
    rep = run_replace_cases(llm, cfg, system, types, ex_texts)
    # 用 config.PROJECT_ROOT：相對路徑從別的資料夾執行會悄悄寫到別處。路徑正本 config.RESULT_DIRS。
    out_dir = os.path.join(PROJECT_ROOT, RESULT_DIRS["judge_examples"])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("judge_examples_%Y%m%d_%H%M%S.json"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": llm.model, "threshold": thr, "rows": rows, "replace_cases": rep}, f, ensure_ascii=False, indent=2, sort_keys=True)
    if any(r["p_build"] is None for r in rows):
        print("⚠️ 有回應拿不到 logprobs（串流沒附？）⇒ 那些 P(建) 是「—」、一律看文字判")
    rule = "看字" if thr is None else f"門檻 {thr}"
    print(f"\n建不建：{len(rows) - wrong}/{len(rows)} 對（{rule}）｜主題句請對照「期望／模型」看")
    low = sum(1 for r in rows if r["label_mass"] is not None and r["label_mass"] < LOW_MASS)
    many = sum(1 for r in rows for n in r["near"] if max(n["example"], n["same_output"]) >= NEAR_SIM)
    print(f"相似 ≥{NEAR_SIM}：{many} 句｜選項合計 <{LOW_MASS}：{low} 句（只標記，不影響判斷）")
    n = {v: sum(1 for r in rep if r["verdict"] == v) for v in ("對", "錯", "測不到")}
    print(f"取代：對 {n['對']}／錯 {n['錯']}／測不到 {n['測不到']}（共 {len(rep)}）")
    if rep[0]["verdict"] != "對":
        print("⚠️ 對照組沒有取代 ⇒ 屬性鍵沒對上，其他情境「舊的留著」不能當成沒問題")
    print(f"模型：{llm.model}｜原始回應：{path}")
    return 1 if wrong or n["錯"] or n["測不到"] else 0


def _main_with_backup(argv: list[str]) -> int:
    import config
    from core.startup_backup import backup_items
    # 開跑前備 source（判斷規則檔）、跑完備結果；失敗只警告（core/startup_backup.py）。
    backup_items(config.BACKUP_CONFIG, PROJECT_ROOT, [("source", None)], "判斷例句開跑")
    try:
        return main(argv)
    finally:
        backup_items(config.BACKUP_CONFIG, PROJECT_ROOT, [("reports", "judge_examples")], "判斷例句結束")


if __name__ == "__main__":
    raise SystemExit(_main_with_backup(sys.argv[1:]))

