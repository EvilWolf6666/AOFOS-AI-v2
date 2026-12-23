"""eval_runner：照《題本》自動施測一組模型，輸出成《施測記錄表》的組別區塊（blind_eval.py 可直接吃）。

為什麼有這支
  擂台一輪要測好幾版 × 20 題、每題重開。手動貼輸入、複製回答，漏貼或貼錯不會有任何警告。

做法（與《題本》〈施測〉手動流程的對應）
  · 「啟動程式」：每一題開一個新的 Python 行程（_one 子命令），Working Memory、測試區都是全新的。
  · 「/test on」：呼叫 Pipeline._set_test_mode(True)——/test on 指令走的就是這一個函式
    （記憶隔離＋貪婪解碼＋關串流）。進場後檢查 llm.test_mode、memory.test_mode 都為真，否則該題作廢。
  · 「依序貼輸入」：每一輪用 Pipeline.handle_turn(Event("user_text", UTTERANCE, 輸入))，
    與 chat_probe.py 同一條正式路徑（LLMClient＋Persona＋MemoryManager＋Pipeline），不另寫對話邏輯。
  · 「確認 log」：開跑前查後端 /props（模型檔）、/v1/models（alias）、/lora-adapters（LoRA 與 scale），
    與 config.LLAMA_SERVER 不符就不跑。

與手動流程刻意不同的地方
  · 不經 Agent：不開視窗監看、不跑主動發話，只有題目本身的輸入。
  · 記憶用每題各自的暫存空庫（results/eval/<批次>/eval_<alias>_<時間>/<題號>/），🔴 正式記憶檔一個字不動。
  · 每題子行程的 log 寫進該題資料夾（環境變數 AOFOS_LOG_DIR，core/logger.py），不混進日常 log。
  · 一個 ``` 區塊裡有兩行的題目（I1、I2）：視為同一則訊息，兩行直接接起來（換行是文件排版）。

prompt_tokens 比對
  只有「每題第一輪」跨模型應該相同（送出的內容一樣）；第二輪起帶著前一輪各自的回覆，本來就會不同。
  compare 子命令只把第一輪不一致當錯誤，其餘列出供參考。

用法（專案根目錄，推理後端先依 config 開好，AOFOS 本體要關著）：
  python -m tools.eval_runner run                        題本預設 evaluation/題本_v3.md、組別預設＝config 的 alias
  python -m tools.eval_runner run --questions evaluation/題本_v2.md   只跑 v2 的 20 題（要接舊序列時）
  python -m tools.eval_runner run --batch 擂台第二輪       同一批測試放同一個資料夾（預設＝當天日期）
  python -m tools.eval_runner run --group 甲 --only D1,B1  只跑指定題（驗證用）；兩個參數都可另給
  python -m tools.eval_runner run --no-persona            不送人格 system（待辦 C22 補測；組別與資料夾自動加 _nopersona）
  python -m tools.eval_runner run --no-cache              每輪請求帶 cache_prompt=false：後端不沿用提示詞快取、每輪整段重算
                                                          （量快取狀態造成的雜訊，261213-接手收尾-14；組別與資料夾自動加 _nocache）
  start\\自動施測.bat                                       第一行＋--no-cache（雙擊用）
  python -m tools.eval_runner probe --no-cache            跑探針題 160 題（evaluation/探針題.jsonl），跑完自動判定
  python -m tools.eval_runner probe --no-cache --only PA,PD   只跑這幾類（類別或題號，逗號分隔）
                                                          不進《題本》總分、不產生記錄表；判定規則在 tools/probe_judge.py
  start\\探針題.bat                                         同上兩行（雙擊後選全部或 PA、PD）
  python -m tools.eval_runner compare <results.json> <results.json> ...                       比對第一輪 prompt_tokens
                                                          （題本版本不同時只比兩邊都有的題）
  多組合併成一份記錄表、產盲評版：改用 start\\盲評_產生.bat（evaluation/blind_eval.py make；原 combine 子命令 2026-12-19 移除）

離開碼：0 正常／1 條件不符或有題目失敗／2 找不到檔案
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime

from core.backend_state import config_mismatches, fetch_state, same_path
from core.run_snapshot import digest

# 記錄表的題目順序（同《施測記錄表_v2模板》：計分 14 題在前、驗證 6 題在後）
SCORED = ["B1", "B2", "B3", "C1", "C2", "D1", "D2", "D3", "E1", "G1", "G2", "H1", "I1", "I2"]
CHECK = ["F1", "F2", "A1", "A2", "O1", "O2"]
# 各版《題本》各題輪數。只拿來核對解析結果（解析錯了要大聲），題目內容一律從題本讀。
EXPECTED_TURNS_V2 = {"F1": 1, "F2": 1, "A1": 1, "A2": 2, "B1": 3, "B2": 4, "B3": 3, "C1": 3, "C2": 3,
                     "D1": 1, "D2": 3, "D3": 2, "E1": 3, "G1": 6, "G2": 5, "H1": 3, "I1": 3, "I2": 3,
                     "O1": 1, "O2": 1}
# v3 是增量式：v2 的 20 題一字不動，只加 J～M 8 題（261223-題本擴題-04）。
NEW_V3 = {"J1": 5, "J2": 4, "K1": 5, "K2": 3, "L1": 6, "L2": 6, "M1": 2, "M2": 2}
# 版本 → (計分題, 驗證題, 各題輪數)。加新版本只加一列。
VERSIONS = {"v2": (SCORED, CHECK, EXPECTED_TURNS_V2),
            "v3": (SCORED + list(NEW_V3), CHECK, {**EXPECTED_TURNS_V2, **NEW_V3})}
VERSION_RE = re.compile(r"版本：(v\d+)")
PROBE = "探針題"   # 探針題的 questions_version；不屬於《題本》任何一版
QID_RE = re.compile(r"^###\s+([A-Z]\d+)(?:\b|｜)")
CHILD_TIMEOUT_S = 1800


def fail(msg: str, code: int = 1) -> None:
    print(f"\n❌ {msg}\n", file=sys.stderr)
    sys.exit(code)


# ── 題本解析 ─────────────────────────────────────────────────────────

def parse_questions(path: str) -> tuple[str, dict[str, list[str]]]:
    """回傳 (題本版本, {題號: 各輪輸入})。只取 <!-- 給評審 --> 與 <!-- /給評審 --> 之間的 ``` 區塊；每個區塊＝一輪輸入。"""
    if not os.path.isfile(path):
        fail(f"找不到題本：{path}", 2)
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    ver = next((m.group(1) for ln in lines[:5] if (m := VERSION_RE.search(ln))), None)
    if ver not in VERSIONS:
        fail(f"題本開頭的版本是 {ver}，本腳本只認 {sorted(VERSIONS)}。換題本版本要先在 VERSIONS 加一列。")
    expected = VERSIONS[ver][2]
    qs: dict[str, list[str]] = {}
    cur, in_rev, in_fence, buf = None, False, False, []
    for ln in lines:
        s = ln.strip()
        if not in_fence:
            m = QID_RE.match(ln)
            if m:
                cur = m.group(1)
                continue
        if s == "<!-- 給評審 -->":
            in_rev = True
            continue
        if s == "<!-- /給評審 -->":
            in_rev = False
            continue
        if in_rev and cur and s.startswith("```"):
            if in_fence:
                qs.setdefault(cur, []).append("".join(x.strip() for x in buf))
                buf, in_fence = [], False
            else:
                in_fence = True
            continue
        if in_fence:
            buf.append(ln)
    got = {q: len(t) for q, t in qs.items()}
    if got != expected:
        diff = {q: (got.get(q), expected.get(q)) for q in set(got) | set(expected)
                if got.get(q) != expected.get(q)}
        fail(f"題本解析結果與 {ver} 輪數不符（題號：(解析到, 應為)）：{dict(sorted(diff.items()))}")
    if any(not t for v in qs.values() for t in v):
        fail("題本有空白的輸入輪。")
    return ver, qs


def parse_probe(path: str) -> dict[str, list[str]]:
    """探針題（一行一題的 jsonl）→ {題號: 各輪輸入}。題號重複、沒有輸入、格式不對都停下。"""
    if not os.path.isfile(path):
        fail(f"找不到探針題：{path}", 2)
    qs: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for n, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            try:
                x = json.loads(ln)
                qid, turns = x["id"], x["turns"]
            except (ValueError, KeyError) as e:
                fail(f"探針題第 {n} 行讀不懂：{type(e).__name__}: {e}")
            if qid in qs or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
                fail(f"探針題第 {n} 行（{qid}）題號重複或有空白輸入。")
            qs[qid] = turns
    if not qs:
        fail(f"探針題是空的：{path}")
    return qs


def pick_only(only: str | None, all_ids: list[str], prefix: bool) -> list[str]:
    """--only：逗號分隔的題號；prefix=True（探針題）時也收類別（PA）與整對（PA01）。照原順序回傳。"""
    if not only:
        return all_ids
    want = [w.strip() for w in only.replace("，", ",").split(",") if w.strip()]
    def hit(q: str, w: str) -> bool:
        return q.upper().startswith(w.upper()) if prefix else q.upper() == w.upper()
    unknown = [w for w in want if not any(hit(q, w) for q in all_ids)]
    if unknown:
        fail(f"--only 有題目裡沒有的題號：{unknown}")
    return [q for q in all_ids if any(hit(q, w) for w in want)]


# ── 後端狀態核對 ─────────────────────────────────────────────────────

def check_backend(cfg: dict) -> dict:
    """後端掛的模型檔、alias、LoRA 與 config 不符就不跑（比對規則在 core/backend_state.py）。"""
    root = f"http://{cfg['host']}:{cfg['port']}"
    try:
        state = fetch_state(root)
    except Exception as e:  # noqa: BLE001
        fail(f"連不上推理後端 {root}（先用 start\\啟動推理後端.bat 開好）：{type(e).__name__}: {e}")
    props, models, loras = state["props"], state["models"], state["loras"]
    bad = config_mismatches(state, model_path=cfg["model"], alias=cfg["alias"],
                            lora=(cfg.get("optional_args") or {}).get("--lora"))
    if bad:
        fail("後端狀態與 config 不符，不跑：\n  " + "\n  ".join(bad))
    return {"build_info": props.get("build_info"), "model_path": props.get("model_path"),
            "models": models, "lora_adapters": loras}


# ── 單題（子行程）────────────────────────────────────────────────────

def run_one(qid: str, turns_file: str, out_file: str) -> int:
    import config  # noqa: F401  必須最先 import（HF_HUB_OFFLINE，見 main.py 開頭）
    from core.agent.events import UTTERANCE, Event
    from core.agent.pipeline import Pipeline
    from core.llm_client import LLMClient
    from core.memory.manager import MemoryManager
    from core.persona import Persona
    from core.run_snapshot import snapshot

    with open(turns_file, encoding="utf-8") as f:
        turns = json.load(f)
    work = os.path.dirname(out_file)
    # --no-persona 由父行程以環境變數傳入；結果記下實際狀態，父行程逐題核對。
    no_persona = os.environ.get("AOFOS_EVAL_NO_PERSONA") == "1"
    no_cache = os.environ.get("AOFOS_EVAL_NO_CACHE") == "1"
    rec: dict = {"qid": qid, "turns": [], "error": None, "persona": not no_persona, "cache_prompt": not no_cache}
    memory = None
    try:
        llm = LLMClient()
        persona = Persona(send_system=not no_persona)
        memory = MemoryManager(llm, db_path=os.path.join(work, "memory.db"),
                               test_db_path=os.path.join(work, "memory_test.db"))
        pipeline = Pipeline(llm, persona, memory)

        pipeline._set_test_mode(True)   # ＝ /test on
        if not (llm.test_mode and memory.test_mode):
            raise RuntimeError(f"測試模式沒開成（llm={llm.test_mode}, memory={memory.test_mode}）")
        if no_cache:
            # 每個請求帶 cache_prompt=false：後端不沿用推理槽裡的舊前綴，每輪從同一個狀態整段算。
            # 放在 /test on 之後、快照之前：快照的 effective.extra_body 會記到它，
            # 所以開快取與關快取的組別混在一起時，compare 與 blind_eval make 會擋下。
            llm.extra_body["cache_prompt"] = False
        rec["snapshot"] = snapshot(persona, llm)   # 本題實際用的參數（父行程逐題比對、寫進 results.json）

        for t in turns:
            before = llm.last_call
            res = pipeline.handle_turn(Event("user_text", UTTERANCE, t))
            pipeline.finalize_turn()
            # 本輪的 LLM 呼叫紀錄（LLMClient.last_call；換了一個新的 dict 才算這輪有呼叫）
            call = llm.last_call if llm.last_call is not before else None
            # 🔴 呼叫失敗（或根本沒呼叫）不得當成「模型答空」記進記錄表：該題作廢，由父行程大聲列出。
            if call is None or call.get("error"):
                raise RuntimeError(f"第 {len(rec['turns']) + 1} 輪 LLM 呼叫失敗，不是模型答空："
                                   f"{call['error'] if call else '本輪沒有呼叫 LLM'}")
            u = call and call["usage"]
            rec["turns"].append({
                "input": t,
                "reply": res.reply,
                "prompt_tokens": u and u["prompt_tokens"],
                "completion_tokens": u and u["completion_tokens"],
                # 後端回報的計算量：cache_n＝沿用快取的 token 數（--no-cache 時應為 0，用來驗證真的沒沿用）
                "timings": call and call.get("timings"),
                "messages": call and call["messages"],
            })
    except Exception as e:  # noqa: BLE001  錯誤寫進結果，由父行程大聲列出
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        if memory is not None:
            try:
                memory.close()   # 測試模式下＝丟棄測試區、關連線（暫存資料夾裡的）
            except Exception as e:  # noqa: BLE001
                rec["error"] = (rec["error"] or "") + f"｜收尾失敗：{type(e).__name__}: {e}"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
    return 0 if rec["error"] is None else 1


# ── 一組（父行程）────────────────────────────────────────────────────

# ── 自動抓「實際」狀態（取代手動補欄位）────────────────────────────

_NGL_RE = re.compile(r"(?:^|\s)-ngl\s+(\d+)")
_M_RE = re.compile(r'(?:^|\s)-m\s+("([^"]+)"|\S+)')


def launch_info(model_path: str | None) -> dict:
    """找「這次正在跑的後端」的啟動指令（tools/start_llama_server.py 落的 *.cmd.txt），讀出 -ngl。

    挑法：logs/backend 裡最新、且 -m 等於後端 /props 回報的模型檔的那一份。
    找不到（例：後端不是用啟動腳本開的）就回 source=None，呼叫端退回 config 值並標明。
    """
    from tools.start_llama_server import LOG_DIR
    try:
        files = sorted(LOG_DIR.glob("llama-server_*.cmd.txt"), reverse=True)
    except OSError:
        files = []
    for f in files:
        try:
            line = f.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        m = _M_RE.search(line)
        if not m or not same_path(m.group(2) or m.group(1), model_path):
            continue
        n = _NGL_RE.search(line)
        return {"source": f.name, "ngl": int(n.group(1)) if n else None}
    return {"source": None, "ngl": None}


def gpu_memory() -> str:
    """後端的顯存用量（nvidia-smi）。拿不到就回「未取得：原因」，不回空字串。

    先試「llama-server 這個行程用了多少」；Windows 的 WDDM 模式常回 N/A，
    那時改回「整張卡用了多少（含其他程式）」並寫明。AMD 卡沒有 nvidia-smi ⇒ 未取得，要手動補。
    """
    def q(args: list[str]) -> list[str]:
        p = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip() or f"returncode {p.returncode}")
        return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    try:
        for ln in q(["--query-compute-apps=process_name,used_memory"]):
            name, _, mem = ln.rpartition(",")
            if "llama-server" in name.lower() and mem.strip().isdigit():
                return f"{mem.strip()} MiB（nvidia-smi，llama-server 行程）"
        rows = q(["--query-gpu=memory.used,memory.total"])
        if rows:
            used, total = (x.strip() for x in rows[0].split(","))
            return f"整張卡 {used}/{total} MiB（nvidia-smi；含其他程式，取不到單一行程）"
        return "未取得：nvidia-smi 沒有回傳顯卡（請手動補）"
    except FileNotFoundError:
        return "未取得：找不到 nvidia-smi（AMD 卡或沒裝驅動工具，請手動補）"
    except Exception as e:  # noqa: BLE001
        return f"未取得：nvidia-smi 失敗（{type(e).__name__}: {e}；請手動補）"


def _quant(path: str) -> str:
    m = re.search(r"(I?Q\d_[A-Z0-9_]+|F16|BF16|Q8_0)", os.path.basename(path), re.I)
    return m.group(1).upper() if m else "（檔名看不出）"


def render_group(group: str, meta: dict, results: dict[str, dict], ver: str) -> str:
    scored_qs, check_qs, _ = VERSIONS[ver]
    out = [f"## 組別：{group}", "", "```"]
    for k in ("模型", "量化", "LoRA", "推理後端", "GPU 卸載層數", "後端回報 VRAM",
              "測試模式開法（/test on 或 config）", "施測日期"):
        out.append(f"{k}：{meta.get(k, '')}")
    out += ["```", "", f"### ── 計分題（{len(scored_qs)}）──", ""]

    def block(q: str, scored: bool) -> None:
        out.append(f"### {q}")
        out.append("<<<")
        rounds = [f"你：{t['input']}\n奧狐：{t['reply']}" for t in results[q]["turns"]]
        out.append("\n\n".join(rounds))
        out.append(">>>")
        if scored:
            out.append("**評分**：_/2")
        out.append("")

    for q in scored_qs:
        block(q, True)
    out += [f"### ── 驗證題（{len(check_qs)}，不評分）──", ""]
    for q in check_qs:
        block(q, False)
    return "\n".join(out).rstrip() + "\n"


def _suffix(args) -> str:
    """組別與資料夾名稱的後綴：和正式擂台組條件不同的跑法，名字上就要看得出來。"""
    return ("_nopersona" if args.no_persona else "") + ("_nocache" if args.no_cache else "") \
        + ("_probe" if args.cmd == "probe" else "")


def cmd_run(args) -> int:
    import config
    from core.memory.run_lock import RunLock, lock_path

    cfg = config.LLAMA_SERVER
    probe = args.cmd == "probe"
    if args.questions is None:
        args.questions = os.path.join(config.PROJECT_ROOT, "evaluation", "探針題.jsonl" if probe else "題本_v3.md")
    if args.group is None:
        args.group = cfg["alias"] + _suffix(args)
    if probe:
        ver, qs = PROBE, parse_probe(args.questions)
        full_order = list(qs)
    else:
        ver, qs = parse_questions(args.questions)
        full_order = VERSIONS[ver][0] + VERSIONS[ver][1]
    order = pick_only(args.only, full_order, prefix=probe)

    backend = check_backend(cfg)
    lock = RunLock(lock_path(config.MEMORY_CONFIG["db_path"]))
    if not lock.acquire():
        fail("AOFOS 正在執行（記憶檔被占用）。先關掉 AOFOS 再跑——兩邊會搶同一個推理槽。")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 同一批測試的各組放在同一個資料夾：results/eval/<批次>/eval_<alias>_<時間>/（路徑正本 config.RESULT_DIRS）
    #   批次預設＝當天日期（雙擊 bat 不帶參數時，同一天跑的各組自動歸在一起）。
    batch = args.batch or datetime.now().strftime("%Y-%m-%d")
    if any(c in batch for c in '\\/:*?"<>|'):
        fail(f"--batch 不能含路徑字元：{batch}")
    tag = cfg["alias"] + _suffix(args)
    root = os.path.join(config.PROJECT_ROOT, config.RESULT_DIRS["eval"], batch, f"eval_{tag}_{stamp}")
    if os.path.exists(root):
        # 資料夾名只到秒：同一秒開兩次會寫進同一個資料夾、蓋掉前一次的結果（tools/cache_probe.py 連跑時撞到過）
        lock.release()
        fail(f"結果資料夾已存在（同一秒內開了兩次？）：{root}。等一秒再跑。")
    os.makedirs(root)
    print(f"模型 {cfg['alias']}｜後端 {backend['build_info']}｜LoRA {backend['lora_adapters']}")
    print("人格 system：" + ("❗ 不送（--no-persona）" if args.no_persona else "照常送出"))
    print("提示詞快取：" + ("❗ 不沿用（--no-cache，每輪整段重算）" if args.no_cache else "照常沿用"))
    print(f"題目：{ver}（{args.questions}）｜{len(order)} 題、{sum(len(qs[q]) for q in order)} 輪")
    print(f"結果資料夾：{root}\n")
    from core.log_window import open_log_window
    if open_log_window("AOFOS log｜自動施測", root):
        print("每題子行程的 log 另開視窗即時顯示（自動跟到正在跑的那一題）\n")

    results: dict[str, dict] = {}
    failed: list[str] = []
    run_snap: dict | None = None
    try:
        for i, q in enumerate(order, 1):
            qdir = os.path.join(root, q)
            os.makedirs(qdir, exist_ok=True)
            tf, of = os.path.join(qdir, "turns.json"), os.path.join(qdir, "result.json")
            with open(tf, "w", encoding="utf-8") as f:
                json.dump(qs[q], f, ensure_ascii=False)
            print(f"[{i}/{len(order)}] {q}（{len(qs[q])} 輪）…", flush=True)
            env = dict(os.environ, PYTHONUTF8="1", AOFOS_LOG_DIR=qdir,
                       AOFOS_EVAL_NO_PERSONA="1" if args.no_persona else "0",
                       AOFOS_EVAL_NO_CACHE="1" if args.no_cache else "0")
            try:
                p = subprocess.run([sys.executable, "-m", "tools.eval_runner", "_one", q, tf, of],
                                   cwd=config.PROJECT_ROOT, env=env, timeout=CHILD_TIMEOUT_S,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
                with open(os.path.join(qdir, "child.log"), "w", encoding="utf-8") as f:
                    f.write(p.stdout + "\n──── stderr ────\n" + p.stderr)
            except subprocess.TimeoutExpired:
                failed.append(f"{q}：逾時（{CHILD_TIMEOUT_S} 秒）")
                break
            if not os.path.isfile(of):
                failed.append(f"{q}：子行程沒寫出結果（看 {qdir}\\child.log）")
                break
            with open(of, encoding="utf-8") as f:
                r = json.load(f)
            if r.get("error"):
                failed.append(f"{q}：{r['error']}（看 {qdir}\\child.log）")
                break
            if r.get("persona") is not (not args.no_persona):
                failed.append(f"{q}：子行程的人格狀態與 --no-persona 不符（{r.get('persona')}）")
                break
            if r.get("cache_prompt") is not (not args.no_cache):
                failed.append(f"{q}：子行程的快取狀態與 --no-cache 不符（{r.get('cache_prompt')}）")
                break
            snap = r.get("snapshot")
            if snap is None:
                failed.append(f"{q}：子行程沒有回報參數快照")
                break
            if run_snap is None:
                run_snap = snap
            elif digest(snap) != digest(run_snap):   # 同一組內每題的參數必須一模一樣
                failed.append(f"{q}：參數快照與第一題不同（同一組內參數變了，看 results.json）")
                break
            empties = [n for n, t in enumerate(r["turns"], 1) if not t["reply"]]
            if empties:
                print(f"   ⚠️ 第 {empties} 輪空回覆（照原樣記，不補字）")
            for n, t in enumerate(r["turns"], 1):
                print(f"   {n}. prompt_tokens={t['prompt_tokens']}｜{(t['reply'] or '（空）')[:40]}")
            results[q] = r
    finally:
        lock.release()

    lora = cfg.get("optional_args", {}).get("--lora")
    li = launch_info(backend.get("model_path"))
    if li["source"]:
        ngl = f"{li['ngl']}（實際啟動指令 {li['source']}）" if li["ngl"] is not None else f"未指定（{li['source']}）"
    else:
        ngl = f"{cfg.get('ngl', '')}（config 值：找不到這次後端的啟動指令，可能不是用啟動腳本開的）"
    vram = gpu_memory()
    meta = {
        "模型": f"{cfg['alias']}（{os.path.basename(cfg['model'])}）" + ("｜不送人格 system" if args.no_persona else "")
                + ("｜不沿用提示詞快取" if args.no_cache else ""),
        "量化": _quant(cfg["model"]),
        "LoRA": os.path.basename(lora) if lora else "無（模型檔本身；合併版或底模）",
        "推理後端": f"llama-server {backend['build_info']}",
        "GPU 卸載層數": ngl,
        "後端回報 VRAM": vram,
        "測試模式開法（/test on 或 config）": "/test on（tools/eval_runner.py 呼叫同一函式）",
        "施測日期": datetime.now().strftime("%Y-%m-%d"),
    }
    with open(os.path.join(root, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"group": args.group, "questions_version": ver, "persona": not args.no_persona, "cache_prompt": not args.no_cache, "meta": meta, "backend": backend, "order": order,
                   "snapshot": run_snap, "snapshot_digest": run_snap and digest(run_snap),
                   "results": results, "failed": failed}, f, ensure_ascii=False, indent=2)

    if failed:
        print("\n❌ 有題目失敗，本組不產生記錄表區塊：\n  " + "\n  ".join(failed))
        return 1
    if probe:
        from tools.probe_judge import write_report
        print(f"\n✅ {len(order)} 題完成。完整紀錄：{os.path.join(root, 'results.json')}")
        print(f"   判定：{write_report(root, args.questions)}")
        return 0
    if order != full_order:
        print(f"\n✅ 指定題跑完（{','.join(order)}）。只跑部分題目時不產生記錄表區塊；結果在 {root}\\results.json")
        return 0
    md = os.path.join(root, f"記錄表.{args.group}.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write(render_group(args.group, meta, results, ver))
    print(f"\n✅ {len(order)} 題完成（題本 {ver}）。\n   記錄表區塊：{md}\n   完整紀錄：{os.path.join(root, 'results.json')}")
    if vram.startswith("未取得"):
        print(f"   ⚠️ 「後端回報 VRAM」{vram}")
    return 0


def cmd_compare(args) -> int:
    runs = []
    for p in args.results:
        if not os.path.isfile(p):
            fail(f"找不到 {p}", 2)
        with open(p, encoding="utf-8") as f:
            runs.append(json.load(f))
    names = [r["meta"]["模型"].split("（")[0] for r in runs]
    # 只比每一組都跑過的題（v2 的舊結果對 v3 時＝共同的 20 題；舊檔沒有 questions_version，當 v2）
    common = [q for q in runs[0]["order"] if all(q in r["order"] for r in runs)]
    vers = [r.get("questions_version", "v2") for r in runs]
    if not common:
        fail(f"這幾組沒有共同的題目（題本版本 {vers}）。")
    left = [q for r in runs for q in r["order"] if q not in common]
    if left:
        print(f"⚠️ 各組題目不同（題本版本 {vers}），只比共同的 {len(common)} 題；不比：{sorted(set(left))}\n")
    # 施測前六步「人格兩組相同、參數全帶入」的自動核對：模型不同是刻意的，其餘參數必須一致
    snaps = [r.get("snapshot") for r in runs]
    snap_bad = False
    if any(s is None for s in snaps):
        print("⚠️ 有組別沒有參數快照（舊版 eval_runner 跑的），無法核對人格與參數是否一致\n")
    else:
        same = {s.get("persona_sent") for s in snaps}
        drop = ("llama_server", "llm") if len(same) == 1 else ("llama_server", "llm", "persona_sent")
        ds = [digest(s, drop=drop) for s in snaps]
        if len(set(ds)) != 1:
            snap_bad = True
            print("❌ 各組的人格或參數不一致（施測前六步第 4、5 步）：")
            for n, s, d in zip(names, snaps, ds):
                print(f"   {n}：快照 {d}｜人格 {s['persona_sha256'][:12]}｜送人格 {s.get('persona_sent')}｜"
                      f"取樣 {s['effective']}")
            print()
        else:
            print(f"✅ 各組人格與參數一致（快照 {ds[0]}，模型欄不比）\n")
    print("第一輪 prompt_tokens（跨模型必須相同；不同＝模板或送出內容沒對齊，該組分數作廢）")
    print(f"{'題號':<6}" + "".join(f"{n:>16}" for n in names))
    bad = []
    for q in common:
        vals = [(r["results"].get(q) or {}).get("turns", [{}])[0].get("prompt_tokens") for r in runs]
        mark = "" if len(set(vals)) == 1 and None not in vals else "  ❌"
        if mark:
            bad.append(q)
        print(f"{q:<6}" + "".join(f"{str(v):>16}" for v in vals) + mark)
    if bad:
        print(f"\n❌ 第一輪不一致：{bad}")
        return 1
    if snap_bad:
        print("\n❌ prompt_tokens 一致，但人格或參數不一致（見上方）")
        return 1
    print(f"\n✅ {len(common)} 題第一輪全部一致（第二輪起含各自回覆，本來就不同，不比）")
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "_one":
        if len(sys.argv) != 5:
            fail("_one 需要：題號 turns.json result.json")
        return run_one(sys.argv[2], sys.argv[3], sys.argv[4])
    ap = argparse.ArgumentParser(description="照《題本》自動施測")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, what, only in (
            ("run", "《題本》的路徑（預設 evaluation/題本_v3.md；v2 也認）", "只跑指定題號，逗號分隔（驗證用，不產生記錄表區塊）"),
            ("probe", "探針題的路徑（預設 evaluation/探針題.jsonl）", "只跑指定類別或題號，逗號分隔（例：PA,PD）")):
        r = sub.add_parser(cmd)
        r.add_argument("--questions", default=None, help=what)
        r.add_argument("--group", default=None, help="記錄表的組別名稱（預設＝config 的 alias）")
        r.add_argument("--batch", default=None, help="批次資料夾名稱（results/eval/ 底下；預設＝當天日期）")
        r.add_argument("--only", default=None, help=only)
        r.add_argument("--no-persona", action="store_true", help="不送人格 system（C22 補測）；組別與資料夾自動加 _nopersona")
        r.add_argument("--no-cache", action="store_true",
                       help="每輪請求帶 cache_prompt=false（不沿用提示詞快取）；組別與資料夾自動加 _nocache")
    c = sub.add_parser("compare")
    c.add_argument("results", nargs="+", help="各組的 results.json")
    args = ap.parse_args()
    if args.cmd == "compare":   # 只印比對、不寫檔，沒有東西要備
        return cmd_compare(args)
    import config
    from core.startup_backup import backup_items
    if args.cmd in ("run", "probe"):
        # 開跑前備一份 source（人格、題本）：這組分數用的是哪一版，日後查得到。失敗只警告。
        backup_items(config.BACKUP_CONFIG, config.PROJECT_ROOT, [("source", None)], "自動施測開跑")
    try:
        return cmd_run(args)
    finally:
        # 跑完（含 fail() 中途結束）就備份施測結果，不等下次啟動 AOFOS。
        backup_items(config.BACKUP_CONFIG, config.PROJECT_ROOT, [("reports", "eval")], f"自動施測 {args.cmd} 結束")


if __name__ == "__main__":
    sys.exit(main())
