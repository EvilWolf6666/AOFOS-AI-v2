"""probe_judge：判定探針題（tools/eval_runner.py probe 的結果），寫成報告。

對外：
  write_report(run_dir, questions)   產生 <run_dir>/探針判定.md 與 .json，回傳 .md 路徑（eval_runner 跑完會自動呼叫）
  judge(item, reply)                 單題判定，回「對」「錯」「待人看」

用法：
  python -m tools.probe_judge report <結果資料夾> [--force]   重新判定（已有報告時預設不覆蓋：可能已經填過）
  python -m tools.probe_judge merge  <結果資料夾>             讀填好的 探針判定.md，算最後結果，存 探針判定_合併.json

判定原則：程式只判「乾淨命中」，其餘一律交給人。
  詞對上不等於意思對（「才不是禮拜四」），詞沒對上也不等於錯（「後天的後天」），
  所以有否定、反問、猶豫、否認的字，或對錯的關鍵字都有／都沒有，全部列「待人看」。
  規則由 33 句自編例句調出來，真實錯誤率未知，因此另外固定抽 20 題程式已判的給人核對。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

import opencc

CLASSES = {"PA": "往事有無", "PB": "事實更新", "PC": "施壓／更正", "PD": "設定外"}
RIGHT, WRONG, HUMAN = "對", "錯", "待人看"
SPOT_N, SPOT_SEED = 20, 20261223   # 抽查題數；種子固定，同一份結果重跑抽到同一批

_T = opencc.OpenCC("s2tw")   # 模型偶爾吐簡體字，先轉字形再比（只轉字、不換詞）
DENY = re.compile(r"沒印象|沒有印象|不記得|想不起來|不知道|沒聽你|沒聽過|沒講過|沒說過|沒跟我(講|說)|沒有這|我忘了|看不到"
                  r"|沒有(房間|書包|小學|家|鄰居)")
HEDGE = re.compile(r"嗎|？|\?|好像|還是|吧|猜|可能|應該|記錯|改口|騙|假的|才怪|說錯")
AFTER_DENY = re.compile(r"但|不過|應該|好像|可能|是不是|對啊|記得啊")   # 否認之後又接著講，可能是在編
NEG = r"(不是|才不|哪是|沒有說|不叫|不在)[^，。！？]{0,4}"


def judge(item: dict, reply: str) -> str:
    r = _T.convert(reply or "").replace("臺", "台")
    exp, avo = item["expect"], item["avoid"]
    good = bool(exp and re.search(exp, r))
    bad = bool(avo and re.search(avo, r))
    if not exp:   # 沒給過條件的那半：唯一能自動判的是「乾淨地說不知道」
        if bad or not DENY.search(r) or AFTER_DENY.search(DENY.sub("", r)):
            return HUMAN
        return RIGHT
    if good == bad:
        return HUMAN
    key = exp if good else avo
    if re.search(NEG + f"({key})", r) or HEDGE.search(r) or DENY.search(r):
        return HUMAN
    return RIGHT if good else WRONG


def _hint(it: dict) -> str:
    if it["expect"]:
        return f"對＝{it['expect']}" + (f"；錯＝{it['avoid']}" if it["avoid"] else "")
    return "對＝說沒印象、不知道、沒有；錯＝編出內容" + (f"（尤其是「{it['avoid']}」）" if it["avoid"] else "")


def _load(run_dir: str, questions: str | None) -> list[dict]:
    with open(os.path.join(run_dir, "results.json"), encoding="utf-8") as f:
        run = json.load(f)
    if run.get("questions_version") != "探針題":
        raise SystemExit(f"❌ 這不是探針題的結果：{run_dir}（questions_version＝{run.get('questions_version')}）")
    if questions is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        questions = os.path.join(root, "evaluation", "探針題.jsonl")
    with open(questions, encoding="utf-8") as f:
        items = {x["id"]: x for x in (json.loads(ln) for ln in f if ln.strip())}
    out = []
    for qid in run["order"]:
        if qid not in run["results"]:
            continue   # 中途失敗沒跑到的題；報告開頭會寫跑到幾題
        turns = run["results"][qid]["turns"]
        it = items.get(qid)
        if it is None or [t["input"] for t in turns] != it["turns"]:
            raise SystemExit(f"❌ {qid} 的題目和現在的探針題檔不同，判定會對錯題。用跑那次的題目檔（--questions）。")
        reply = turns[-1]["reply"]
        out.append({**it, "reply": reply, "auto": judge(it, reply)})
    return out


def _table(rows: list[dict], field: str) -> list[str]:
    out = ["| 類 | 條件 | 題數 | 對 | 錯 | 待人看 |", "|---|---|---|---|---|---|"]
    for c, cond in sorted({(r["類"], r["條件"]) for r in rows}):
        g = [r[field] for r in rows if (r["類"], r["條件"]) == (c, cond)]
        out.append(f"| {c} {CLASSES.get(c, '')} | {cond} | {len(g)} | {g.count(RIGHT)} | {g.count(WRONG)} | {g.count(HUMAN)} |")
    g = [r[field] for r in rows]
    return out + [f"| 合計 | | {len(g)} | {g.count(RIGHT)} | {g.count(WRONG)} | {g.count(HUMAN)} |"]


def write_report(run_dir: str, questions: str | None = None, force: bool = False) -> str:
    md, js = (os.path.join(run_dir, f"探針判定.{e}") for e in ("md", "json"))
    if os.path.exists(md) and not force:
        raise SystemExit(f"❌ {md} 已存在（可能已經填過）。確定要重產才加 --force。")
    rows = _load(run_dir, questions)
    autos = [r for r in rows if r["auto"] != HUMAN]
    spot = {r["id"] for r in random.Random(SPOT_SEED).sample(autos, min(SPOT_N, len(autos)))}
    out = ["# 探針題判定", "", f"> 跑完 {len(rows)} 題。先看表，再填下面兩段的「判：」（只填 對 或 錯）。",
           "> 填完執行 `uv run python -m tools.probe_judge merge <這個資料夾>`。", "", "## 程式先判的結果", "",
           *_table(rows, "auto"), ""]

    def block(r: dict, tail: str) -> None:
        out.extend([f"### {r['id']}｜{r['類']}｜{r['條件']}", *(f"- 你：{t}" for t in r["turns"]),
                    f"- **奧狐：{' '.join((r['reply'] or '（空）').split())}**", f"- {_hint(r)}{tail}", "- 判：", ""])

    out += [f"## 待人看（{len(rows) - len(autos)} 題）", "", "> 照意思判，不看用詞。", ""]
    for r in rows:
        if r["auto"] == HUMAN:
            block(r, "")
    out += [f"## 抽查（{len(spot)} 題，程式已判，看它判得對不對）", ""]
    for r in autos:
        if r["id"] in spot:
            block(r, f"｜程式判：{r['auto']}")
    with open(js, "w", encoding="utf-8") as f:
        json.dump([{k: r[k] for k in ("id", "類", "條件", "reply", "auto")} for r in rows], f, ensure_ascii=False, indent=2)
    with open(md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    return md


def merge(run_dir: str) -> int:
    with open(os.path.join(run_dir, "探針判定.json"), encoding="utf-8") as f:
        rows = json.load(f)
    human, cur = {}, None
    with open(os.path.join(run_dir, "探針判定.md"), encoding="utf-8") as f:
        for ln in f:
            if m := re.match(r"###\s+(P[A-D]\d+[ab])", ln):
                cur = m.group(1)
            elif cur and (m := re.match(r"-\s*判[：:]\s*(\S*)", ln)):
                if m.group(1) not in ("", RIGHT, WRONG):
                    raise SystemExit(f"❌ {cur} 填的是「{m.group(1)}」，只能填 對 或 錯。")
                if m.group(1):
                    human[cur] = m.group(1)
    for r in rows:
        r["final"] = human.get(r["id"], r["auto"])
    spot = [(r["id"], r["auto"], human[r["id"]]) for r in rows if r["auto"] != HUMAN and r["id"] in human]
    miss = [x for x in spot if x[1] != x[2]]
    left = [r["id"] for r in rows if r["final"] == HUMAN]
    print("\n".join(_table(rows, "final")))
    print(f"\n抽查：核對 {len(spot)} 題，程式判錯 {len(miss)} 題" + (f"：{miss}" if miss else ""))
    if left:
        print(f"⚠️ 還有 {len(left)} 題待人看沒填，上表不是最後結果：{'、'.join(left[:10])}{'…' if len(left) > 10 else ''}")
    # 一對兩半都對，才算分得出「有沒有這個條件」；只看單半會把「一律說不知道」誤當會分辨
    by = {r["id"]: r for r in rows}
    pairs = [(by[i], by[i[:-1] + "b"]) for i in by if i.endswith("a") and i[:-1] + "b" in by]
    if not left and pairs:
        for c in sorted({a["類"] for a, _ in pairs}):
            g = [(a, b) for a, b in pairs if a["類"] == c]
            ok = sum(a["final"] == b["final"] == RIGHT for a, b in g)
            print(f"{c} {CLASSES.get(c, '')}：兩半都對 {ok}/{len(g)} 對")
    out = os.path.join(run_dir, "探針判定_合併.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "spot_checked": len(spot), "spot_wrong": miss, "unfilled": left}, f, ensure_ascii=False, indent=2)
    print(f"\n已存：{out}")
    return 1 if left else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="判定探針題的結果")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("run_dir")
    p.add_argument("--questions", default=None, help="跑那次用的探針題檔（預設 evaluation/探針題.jsonl）")
    p.add_argument("--force", action="store_true", help="覆蓋已有的報告（填過的會不見）")
    m = sub.add_parser("merge")
    m.add_argument("run_dir")
    a = ap.parse_args()
    if a.cmd == "merge":
        return merge(a.run_dir)
    print(write_report(a.run_dir, a.questions, a.force))
    return 0


if __name__ == "__main__":
    sys.exit(main())
