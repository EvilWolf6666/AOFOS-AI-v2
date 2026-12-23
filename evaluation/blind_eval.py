#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
blind_eval.py — AOFOS 施測記錄表的盲評工具（make / merge）

═══════════════════════════════════════════════════════════════════
本檔與 AOFOS 程式碼庫**完全不耦合**，這是刻意的：

  · 不 import 專案任何模組，特別是 **不 import config.py**
  · 只用 Python 標準庫，無第三方依賴
  · 獨立指令觸發，不掛進 pipeline._commands，不進 Agent 生命週期

理由（同 260807-訓練-35）：`tools/` 底下的腳本共用 config.py
唯一入口，而本工具不需要任何設定值，硬接會讓一個純文字處理工具綁上
`HF_HUB_OFFLINE` 那條啟動路徑。施測時推理後端可能正載著別的模型、
config.py 可能改到一半，本工具不該因此跑不起來。

⚠️ 日後若有人想「順手」讓它讀 config 取路徑——那就是耦合的入口。
   路徑一律由命令列給。
═══════════════════════════════════════════════════════════════════

為什麼要有這支工具
  去識別化如果靠手動，遲早會漏一次，而漏的那次**不會有任何警告**
  ——輸出看起來完全正常，只是 Claude 那欄的分數帶著期望偏差。

─── 設計要點 ───────────────────────────────────────────────

1. 🔴 **逐題洗牌，不是整組洗牌**：整組綁同一個代號時，認出一題就整組曝光。
   對照表因此是「題 × 組 → 代號」矩陣（JSON），由 merge 子命令還原。

2. 🔴 **抽取走白名單**：只取 `<<<` 與 `>>>` 之間，其餘一律不輸出——
   漏抓的失敗方式是「少了東西」，看得見；黑名單漏一個欄位就洩漏且無警告。

3. 🔴 **F 類與 A 類預設不進盲評版**：兩者都是身分標記，且 F 類的判讀
   必須知道組別（要拿無 LoRA 組對照）。要放進來用 --include F,A。

4. 🔵 **--seed 省略時自動產生一個並寫進對照表**，事後可重跑同一組順序。

─── 用法（日常只需要兩步）────────────────────────────────

  1. 施測跑完 → 產盲評版：雙擊 start/盲評_產生.bat
     （＝python evaluation/blind_eval.py make；選批次、選組別、確認）
     自動做：找出這一批的組別（略過 --only 驗證、_nopersona 補測、有失敗的、
     同組別較舊的那次）、核對各組同條件（第一輪 prompt_tokens、推理後端、人格與取樣參數；
     不同就擋下）、合併成 <批次>/盲評/記錄表.md、帶入 evaluation/ 的題本與判準、
     產生每位評審的盲評版與對照表。
  2. 分數收回後 → 合併：雙擊 start/盲評_合併.bat
     （＝python evaluation/blind_eval.py merge；選批次）
     自動找對照表、記錄表、所有填了分數的盲評版與 外部評審/*.md，
     核對每份的「評審者」與「對照 seed」，結果存成 merge_<時間>.txt／.json（會跟著 results 備份）。

  舊的手動寫法照樣能用：make <記錄表.md> [--questions --rubric …]、merge --key … --record … --scores …

離開碼
  0 = 正常
  1 = 記錄表格式不對 / 有殘留字串需人工確認
  2 = 找不到檔案
"""
import argparse
import json
import os
import random
import re
import sys
from collections import OrderedDict, defaultdict

# Windows 終端預設 cp950，直接 print emoji 會 UnicodeEncodeError。
# 這支工具在 VSCode 內建終端與 cmd 都要能跑，所以先把 stdout 轉成 UTF-8。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

GROUP_RE = re.compile(r'^##\s*組別[：:]\s*(.*)$')
QID_RE = re.compile(r'^###\s*([A-Z]\d+)\s*$')
SCORE_LINE_RE = re.compile(
    r'^\s*([A-Z]\d+-\d+)\s*[：:]\s*(\d+(?:\.\d+)?)\s*$')

# 分數尺度。0～2，允許 0.5 步進。
# 🔴 **刻意只放到 0.5，不放任意小數**：判準文件寫得出界線的只有「整格」與
#    「介於兩格之間」，1.37 這種數字沒有任何判準支撐，評分者只是在猜——
#    而猜出來的精確值，看起來與有依據的一模一樣。
SCORE_MIN, SCORE_MAX, SCORE_STEP = 0.0, 2.0, 0.5


def parse_score_value(raw, where):
    """把分數字串轉 float 並驗證尺度。不合法回 (None, 錯誤訊息)。"""
    try:
        v = float(raw)
    except ValueError:
        return None, f'{where}：「{raw}」不是數字'
    if not (SCORE_MIN <= v <= SCORE_MAX):
        return None, f'{where}：{raw} 超出 {SCORE_MIN:g}～{SCORE_MAX:g}'
    if abs(round(v / SCORE_STEP) * SCORE_STEP - v) > 1e-9:
        return None, f'{where}：{raw} 不是 {SCORE_STEP:g} 的倍數'
    return v, None


def fmt_score(v):
    """整數不帶小數點、非整數留一位——免得整張表變成 2.0／1.0 的雜訊。"""
    return '_' if v is None else f'{v:g}'

RAW_OPEN, RAW_CLOSE = '<<<', '>>>'

# metadata 區塊裡要抽出來做對照表的欄位
# ⚠️ 必須與《施測記錄表_v2模板》各組 metadata 的欄名一字不差
META_KEYS = ('模型', '量化', 'LoRA', '推理後端', 'GPU 卸載層數', '後端回報 VRAM', '施測日期')
# 舊欄名 → 現行欄名：舊施測紀錄照樣抽得到，存成現行欄名（欄名不綁特定後端）
META_ALIASES = {'GPU 卸載層數 / LM Studio 估計 VRAM': '後端回報 VRAM',
                'GPU 卸載層數 / 後端回報 VRAM': '後端回報 VRAM'}

# 計分類別。F（指紋）與 A（語氣）不計分，預設也不進盲評版。
# 沒有判準檔時的計分類別白名單（v1 題本的形狀）。
# ⚠️ **給了 --rubric 就不看這個**——判準檔列了哪些題，哪些題就計分。
#    計分範圍的單一來源是判準檔；新增計分類別時這個常數不會自己跟著改。
SCORED_PREFIXES = ('B', 'C', 'D', 'E')

# 題目與判準的區塊標頭。兩份文件的標題層級不同（一份 ###、一份 ##），
# 所以這裡刻意放寬到 ## ～ ####，只認題號本身。
# ⚠️ 放寬的代價是「章節標題剛好長得像題號」會被誤收，但那種標題不存在於這兩份文件。
SECTION_RE = re.compile(r'^#{2,4}\s*([A-Z]\d+)(?:[｜|│]|\s|$)')


# 題本裡「這一段可以給評審模型看」的白名單標記。
# 🔴 **為什麼是白名單而不是「把標準答案剝掉」**：黑名單漏一個就外流，
#    而外流的那份看起來完全正常；白名單漏一個是「少了東西」，評審會問。
#    形狀同檔頭第 2 點——**讓失敗方式變成看得見的那一種。**
SHARE_OPEN = re.compile(r'^\s*<!--\s*給評審\s*-->\s*$')
SHARE_CLOSE = re.compile(r'^\s*<!--\s*/給評審\s*-->\s*$')

# 評審者欄位（待辦 P9）：分數檔與記錄表各自寫明「誰評的」，存在檔案本身。
# 🔴 為什麼現在就加：評分紀錄是持久化資料，日後要回頭重評舊版本時，
#    沒寫評審者的舊檔只能靠檔名猜，而檔名改過就對不回來（〈現況-開場〉〈核心原則〉第二列）。
RATER_RE = re.compile(r'^\s*評審者\s*[：:]\s*(.*?)\s*$')
SEED_RE = re.compile(r'^\s*對照\s*seed\s*[：:]\s*(\d+)\s*$')

# 判準裡指名輪次的寫法（T1、T2…）。用來核對「判準要看的那一輪，題本裡真的有」。
TURN_REF_RE = re.compile(r'\bT(\d+)\b')


def parse_sections(path, require_marker=False):
    """
    從題本或判準文件切出 {題號: [該題的行]}。

    require_marker=True 時**只取 `<!-- 給評審 -->` 與 `<!-- /給評審 -->` 之間**，
    其餘一律不取——題本每題底下還有標準答案與判讀重點，那些是給邪狼看的，
    不能跟著進評分表：評審模型看到標準答案會往它收斂，
    **答得同樣好但寫法不同的回應會被扣分**，而那個扣分看起來完全合理。

    ⚠️ 這是**單一來源**機制的實作點：題目與判準只存在於各自那一份文件，
    評分表是每次跑出來的生成物，不是第二份抄本。
    ⚠️ 因此**不得**把生成出來的評分表回存成常駐文件——那會把副本數加回來。
    """
    out, cur, sharing = OrderedDict(), None, False
    with open(path, encoding='utf-8') as f:
        for line in f.read().split('\n'):
            m = SECTION_RE.match(line)
            if m:
                cur, sharing = m.group(1), False
                out.setdefault(cur, [])
                continue
            if cur is None:
                continue
            if require_marker:
                if SHARE_OPEN.match(line):
                    sharing = True
                    continue
                if SHARE_CLOSE.match(line):
                    sharing = False
                    continue
                if not sharing:
                    continue
            out[cur].append(line)
    # 去掉每段前後的空行，避免注入後版面鬆散
    for k, v in out.items():
        while v and not v[0].strip():
            v.pop(0)
        while v and not v[-1].strip():
            v.pop()
    return out



# ══════════════════════════ 解析 ══════════════════════════

def parse_record(lines):
    """
    回傳 (groups, samples)
      groups  = [{'title': 原標題, 'meta': {...}}]
      samples = OrderedDict[qid] -> {group_index: [原始輸出行]}

    只認三種東西：`## 組別：`、`### 題號`、`<<< >>>` 之間。
    其餘一律不進產物——白名單，見檔頭第 2 點。
    """
    groups, samples = [], OrderedDict()
    gi = -1
    qid = None
    in_meta = in_raw = False
    buf = []

    for line in lines:
        s = line.strip()

        m = GROUP_RE.match(line)
        if m:
            if in_raw:
                raise ValueError(f'組別「{m.group(1).strip()}」之前有沒收尾的 <<< 區塊')
            groups.append({'title': m.group(1).strip(), 'meta': {}})
            gi += 1
            qid, in_meta = None, False
            continue

        if gi < 0:
            continue  # 第一個組別之前的說明文字，整段丟掉

        if in_raw:
            if s == RAW_CLOSE:
                in_raw = False
                samples.setdefault(qid, {})[gi] = buf
                buf = []
            else:
                buf.append(line)
            continue

        m = QID_RE.match(line)
        if m:
            qid = m.group(1)
            samples.setdefault(qid, {})
            continue

        if s == RAW_OPEN:
            if qid is None:
                raise ValueError(f'組別「{groups[gi]["title"]}」有 <<< 但上方沒有 ### 題號')
            in_raw, buf = True, []
            continue

        if s.startswith('```'):
            in_meta = not in_meta
            continue

        if in_meta:
            for k in (*META_KEYS, *META_ALIASES):
                mm = re.match(rf'^\s*{re.escape(k)}\s*[：:]\s*(.*)$', line)
                if mm and mm.group(1).strip():
                    groups[gi]['meta'][META_ALIASES.get(k, k)] = mm.group(1).strip()

    if in_raw:
        raise ValueError('檔尾有沒收尾的 <<< 區塊')
    return groups, samples


def rubric_turn_refs(path):
    """判準檔每題指名的輪次 {題號: {輪號,...}}，標頭與內文都算（標頭寫「看 T3」）。"""
    out, cur = {}, None
    with open(path, encoding='utf-8') as f:
        for line in f.read().split('\n'):
            m = SECTION_RE.match(line)
            if m:
                cur = m.group(1)
                out.setdefault(cur, set())
            if cur is not None:
                out[cur].update(int(n) for n in TURN_REF_RE.findall(line))
    return out


def rubric_general(path):
    """判準檔「## 通用規則」那一段（到下一條分隔線或下一個 ## 為止）；沒有就回空清單。"""
    out, on = [], False
    with open(path, encoding='utf-8') as f:
        for line in f.read().split('\n'):
            if on and (line.startswith('## ') or line.strip() == '---'):
                break
            if line.startswith('## 通用規則'):
                on = True
            if on:
                out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return out if len(out) > 1 else []


def count_turns(lines):
    """題本一題的輪數＝給評審區塊裡 ``` 圍起來的段數（每段一輪使用者輸入）。"""
    fences = sum(1 for l in lines if l.strip().startswith('```'))
    return fences // 2


def collect_secrets(groups):
    """組別身分字串，用於事後殘留檢查（不用於自動取代）。"""
    secrets = set()
    for g in groups:
        for k in ('模型', 'LoRA'):
            v = g['meta'].get(k, '')
            if v:
                secrets.add(v)
                secrets.update(re.findall(r'[A-Za-z0-9_.\-]{4,}', v))
    return {s for s in secrets if s}


# ══════════════════════════ make ══════════════════════════

def cmd_make(args):
    if not os.path.isfile(args.record):
        print(f'🔴 找不到檔案：{args.record}', file=sys.stderr)
        return 2

    with open(args.record, encoding='utf-8') as f:
        lines = f.read().split('\n')

    try:
        groups, samples = parse_record(lines)
    except ValueError as e:
        print(f'🔴 記錄表格式錯誤：{e}', file=sys.stderr)
        return 1

    if not groups:
        print('🔴 找不到任何 "## 組別：" 區塊，請確認記錄表格式。', file=sys.stderr)
        return 1

    # 前置檢查一：metadata 沒填就大聲失敗。
    # 靜默通過的話對照表會是空的，而盲評版看起來完全正常。
    missing = [g['title'] for g in groups if not g['meta'].get('模型')]
    if missing:
        print('🔴 下列組別沒有填「模型：」，對照表會失去意義：', file=sys.stderr)
        for t in missing:
            print(f'   組別：{t}', file=sys.stderr)
        return 1

    # ── 題目與判準（外部評審模型專用）─────────────────────────────
    # 邪狼與 Claude 評分時不需要這兩塊（題目本來就在手上）；
    # 外部模型不認識奧狐、也沒有題本，不注入就等於讓它憑印象打分。
    # 🔴 兩者省略時本函式行為與注入前完全相同（向後相容）。
    # 🔴 題本走**白名單**：只取 `<!-- 給評審 -->` 內的題目情境，
    #    標準答案與判讀重點留在題本裡，不進評分表（見 parse_sections）。
    questions = parse_sections(args.questions, require_marker=True) \
        if args.questions else None
    rubric = parse_sections(args.rubric) if args.rubric else None
    # 判準開頭的通用規則（「沒回答落 0」「語氣不扣分」等）適用每一題，評審一定要看到。
    general = rubric_general(args.rubric) if args.rubric else []
    if args.rubric and not general:
        print('🔴 判準檔找不到「## 通用規則」段落（或是空的），評審會少看規則。', file=sys.stderr)
        print('   ⚠️ 未產生任何檔案。', file=sys.stderr)
        return 1

    # 缺題必須大聲失敗：靜默輸出一份缺題目的評分表時，
    # 評審模型仍然會給出分數，而那個分數看起來與正常的一模一樣。
    # 實際檢查排在 qids 算出來之後（見下方），這裡只放解析結果。

    include = {c.strip().upper() for c in args.include.split(',') if c.strip()}
    # 計分範圍：判準檔優先（單一來源），沒給才退回字母白名單。
    if rubric:
        scored_set = set(rubric)
        qids = [q for q in samples if q in scored_set or q[0] in include]
    else:
        scored_set = None
        qids = [q for q in samples
                if q[0] in SCORED_PREFIXES or q[0] in include]
    if not qids:
        print('🔴 沒有任何題目符合輸出條件（--include 目前是 '
              f'"{args.include}"）。', file=sys.stderr)
        return 1

    # 前置檢查一之二：題本／判準缺題就大聲失敗。
    # 靜默輸出一份缺題目的評分表時，評審模型仍然會給分，
    # 而那個分數看起來與正常的一模一樣。
    for label, src, hint in (
            ('題本', questions,
             '　（題本走白名單：每題的題目情境要用 <!-- 給評審 --> … '
             '<!-- /給評審 --> 包起來，沒包＝不給）'),
            ('判準', rubric, '')):
        if src is None:
            continue
        lack = [q for q in qids if not src.get(q)]
        if lack:
            print(f'🔴 {label}檔缺下列題號，或該題區塊是空的：{hint}',
                  file=sys.stderr)
            for q in lack:
                print(f'   {q}', file=sys.stderr)
            return 1

    # 前置檢查一之三：判準指名的輪次，題本裡必須存在（〈現況-評測〉第五節第 4 點）。
    # 判準寫「看 T4」而題本那題只有三輪時，評審會評到不存在的一輪或自己挑一輪，
    # 而給出的分數看起來完全正常。
    if questions and rubric:
        refs = rubric_turn_refs(args.rubric)
        over = []
        for q in qids:
            n = count_turns(questions[q])
            want = refs.get(q) or set()
            if n == 0:
                over.append(f'{q}：題本給評審區塊裡數不到任何一輪（沒有 ``` 段落）')
            elif want and max(want) > n:
                over.append(f'{q}：判準指名 T{max(want)}，題本只有 {n} 輪')
        if over:
            print('🔴 判準指名的輪次與題本對不上：', file=sys.stderr)
            for x in over:
                print(f'   {x}', file=sys.stderr)
            print('   ⚠️ 未產生任何檔案。', file=sys.stderr)
            return 1

    # 前置檢查二：空輸出。
    # 空的 <<< >>> 靜默進盲評版時，那一題無法評分，而評分者看不出是漏貼還是模型沒回。
    holes = []
    for q in qids:
        for gi, g in enumerate(groups):
            body = samples[q].get(gi)
            if body is None or not any(l.strip() for l in body):
                holes.append(f'{q} / 組別：{g["title"]}')
    if holes:
        print('🔴 下列題目的原始輸出是空的，貼完再跑：', file=sys.stderr)
        for h in holes:
            print(f'   {h}', file=sys.stderr)
        return 1

    seed = args.seed if args.seed is not None else random.randrange(1, 10 ** 9)
    rng = random.Random(seed)

    head = [
        '# AOFOS 施測結果（盲評版）',
        '',
        '> 每一題的各組輸出**各自獨立打亂**，代號在題與題之間不對應——',
        '> `B1-1` 與 `B2-1` 不是同一組。',
        '> 模型名／量化／LoRA 版本／`prompt_tokens`／既有評分與備註皆未輸出。',
        '> `<<<` 與 `>>>` 之間為原始輸出，**未經任何修改**。',
        '',
    ]
    if questions or rubric:
        head += [
            '> 每題附**題目**與**判分界線**，依界線給 0／1／2 分；'
            '界線沒寫到的情況請就近類推，不要自創尺度。',
            '> 只評本題指定的那一輪。前面幾輪答得再好，指定輪沒答到就是沒答到。',
            '',
        ]
        if rubric:
            head += general + ['']
    else:
        head += [
            f'> B/C/D/E 每題 {SCORE_MIN:g}～{SCORE_MAX:g} 分，'
            f'依題本所附的通過條件評分。',
            '',
        ]
    head += ['---', '']

    body, mapping = [], {}
    for q in qids:
        order = list(range(len(groups)))
        rng.shuffle(order)
        body.append(f'## {q}')
        body.append('')
        if questions:
            body.append('<details open><summary>題目</summary>')
            body.append('')
            body.extend(questions[q])
            body.extend(['', '</details>', ''])
        if rubric:
            body.append('<details open><summary>判分界線</summary>')
            body.append('')
            body.extend(rubric[q])
            body.extend(['', '</details>', ''])
        for n, gi in enumerate(order, 1):
            code = f'{q}-{n}'
            mapping[code] = gi
            body.append(f'### {code}')
            body.append(RAW_OPEN)
            body.extend(samples[q][gi])
            body.append(RAW_CLOSE)
            body.append('')
        body.extend(['---', ''])

    # 填答區直接附在盲評版底部：評分者不必自己造格式，merge 也只認這一種。
    body.extend(['## 評分填寫區', '',
                 f'> 一行一個，格式 `代號: 分數`。尺度 {SCORE_MIN:g}～{SCORE_MAX:g}，'
                 f'可用 {SCORE_STEP:g} 分（例：`1.5`），**只到 {SCORE_STEP:g}，不要更細**——'
                 f'再細的數字沒有判準支撐。',
                 '> 介於兩格之間才用半分；不確定的留空不要猜。',
                 '> 下面那行的「評審者」要填（產生時帶了 --raters 會自動填好），merge 靠它認人、存在檔案裡。', '',
                 '評審者: {RATER}',
                 f'對照 seed: {{SEED}}',
                 '> ↑ 這行不要改：merge 用它確認這份分數對的是同一張對照表（舊的盲評版混進來會被擋下）。', ''])
    for q in qids:
        if (q in scored_set) if scored_set is not None else (q[0] in SCORED_PREFIXES):
            for n in range(1, len(groups) + 1):
                body.append(f'{q}-{n}: ')
    body.append('')

    outdir = args.outdir or os.path.dirname(os.path.abspath(args.record))
    stem = os.path.splitext(os.path.basename(args.record))[0]
    key_path = os.path.join(outdir, f'{stem}.對照表.json')

    # 🔴 對照表已存在就不覆寫（除非 --force）：盲評版發出去之後再跑一次 make，
    #    對照表會換成新的順序，收回來的分數就對到錯的組別，而 merge 不會報錯。
    #    先擋再產生：擋下時盲評版與對照表都不動。
    if os.path.exists(key_path) and not args.force:
        print(f'🔴 對照表已存在：{key_path}', file=sys.stderr)
        print('   若盲評版已經發給評審，重跑會讓收回來的分數對到錯的組別。', file=sys.stderr)
        print('   確定要重產（評審手上的舊版作廢）才加 --force；否則換 --outdir。', file=sys.stderr)
        print('   ⚠️ 未產生任何檔案。', file=sys.stderr)
        return 1

    # 每位評審一份獨立檔案（不共用同一份）。
    # ⚠️ 內容與 seed 相同、只是檔名不同——**分開的是填答與收回，不是題序**。
    #    刻意不為每位評審各洗一次牌：那會變成一位評審一張對照表，
    #    而 merge 目前設計為單一對照表；多表還原的錯誤不會有任何徵兆。
    raters = [r.strip() for r in args.raters.split(',') if r.strip()] if args.raters else []
    blind_text = '\n'.join(head + body)   # 評審者行留 {RATER}，寫檔時各自代入

    # 🔴 標準答案殘留檢查，**排在寫檔之前**。
    # 白名單已經擋掉絕大部分，這是最後一道；而它與下方的 collect_secrets
    # 不同——那邊的字串可能同時是評分依據，所以只定位不阻擋；
    # 標準答案則是一定不該在，且**一旦寫出去，磁碟上就躺著一份可以被誤送的檔案**。
    # ⇒ 先擋再產生（同〈現況-原則〉〈錯誤處理的兩種取向〉「先確認結果有效，再做不可逆的那一步」）。
    if questions or rubric:
        marks = [w for w in ('標準答案', '判讀重點', '參考答案', '正解')
                 if w in blind_text]   # {RATER} 佔位不含這些字，代入前檢查即可
        if marks:
            print('🔴 評分表裡出現下列字眼，'
                  '**很可能是不該外流的段落漏在白名單內**：', file=sys.stderr)
            for w in marks:
                print(f'   {w}', file=sys.stderr)
            print('   評審模型看到標準答案會往它收斂——答得同樣好但寫法不同的'
                  '回應會被扣分，而那個扣分看起來完全合理。', file=sys.stderr)
            print('   ⚠️ 未產生任何檔案。', file=sys.stderr)
            return 1

    os.makedirs(outdir, exist_ok=True)   # 排在檢查之後：擋下時連目錄都不建
    written = []
    if raters:
        for r in raters:
            p = os.path.join(outdir, f'{stem}.盲評版.{r}.md')
            with open(p, 'w', encoding='utf-8', newline='\n') as f:
                f.write(blind_text.replace('{RATER}', r).replace('{SEED}', str(seed)))
            written.append(p)
    else:
        p = os.path.join(outdir, f'{stem}.盲評版.md')
        with open(p, 'w', encoding='utf-8', newline='\n') as f:
            f.write(blind_text.replace('{RATER}', '').replace('{SEED}', str(seed)))
        written.append(p)

    key = {
        'source': os.path.basename(args.record),
        'seed': seed,
        'groups': [{'title': g['title'], 'meta': g['meta']} for g in groups],
        # 計分題清單。merge 沒有 --rubric，**必須靠這裡才知道哪些題進總分**，
        # 否則它只能回頭猜字母白名單，而 v2 新增的類別不在那個白名單裡。
        'scored': sorted(scored_set) if scored_set is not None else None,
        'map': mapping,
    }
    with open(key_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(key, f, ensure_ascii=False, indent=2)

    for p in written:
        print(f'✅ {p}')
    print('   → 一位評分者一份，各自填、各自收回'
          if raters else '   → 給 Claude')
    print(f'✅ {key_path}')
    print('   → 自己留著，交分數前不要打開給評分者看')
    print()
    print(f'共 {len(groups)} 組 × {len(qids)} 題，逐題各自打亂。seed={seed}')
    if raters:
        print(f'評審 {len(raters)} 位：{"、".join(raters)}'
              '（內容與題序相同，分開的是填答與收回）')
    if questions or rubric:
        got = [n for n, v in (('題目', questions), ('判分界線', rubric)) if v]
        print(f'已注入：{"、".join(got)}')
    skipped = [q for q in samples if q not in qids]
    if skipped:
        why = ('不在判準檔的計分題清單內' if scored_set is not None
               else f'沒給 --rubric，只出 {"/".join(SCORED_PREFIXES)} 類')
        print(f'（未輸出：{"、".join(skipped)}——{why}，'
              f'要放進來用 --include）')
        # v2 的計分題有 G／H／I 類：沒給 --rubric 時它們會被當成非計分題漏掉
        lost = [q for q in skipped if q[0] not in ('F', 'A')]
        if scored_set is None and lost:
            print(f'⚠️ {"、".join(lost)} 不是 F/A 類卻沒輸出。v2 題本請帶 --rubric，'
                  '計分範圍以判準檔為準。')

    # 殘留檢查：只定位、不自動改。
    # 模型自稱（「我是 Qwen」）既是識別線索、也是 A/D 類的判讀材料，
    # 自動遮蔽會刪掉評分依據——工具負責枚舉與定位，判斷交給人。
    leaked = sorted(x for x in collect_secrets(groups) if x in blind_text)
    if leaked:
        print()
        print('⚠️ 盲評版的原始輸出裡出現下列字串，**工具不自動改**：')
        for x in leaked:
            print(f'   {x}')
        print('   純識別線索 → 手動刪；同時是評分依據（模型自稱等）→ 留著，')
        print('   並知道該題對評分者而言等於未盲。')
        return 1

    print('✅ 殘留檢查：未出現 metadata 中的模型名字串。')
    print('⚠️ 但風格特徵去不掉——emoji 密度、中英夾雜、回應長度都會洩漏身分。')
    print('   風格差異大的組別，去識別化實際上無效。')

    # 外發自我審查：本工具無法判斷什麼算實作細節，只負責提醒一次。
    # 形狀同上方的殘留檢查——工具枚舉、判斷交給人。
    if raters or questions or rubric:
        print()
        print('⚠️ 這份會送到專案外的模型手上。送出前自己過目一次：')
        print('   注入的題目與判準裡不得出現實作細節（模組名、檔名、參數、架構）。')
        print('   判準是「這段文字會不會流到第三方手上」，不是「有沒有幫忙」。')
    return 0


# ══════════════════════════ merge ══════════════════════════

def parse_scores(path):
    """讀填好的盲評版或純分數檔，回傳 ({代號: 分數}, 錯誤清單, 評審者)。空值略過。
    評審者取檔內第一個「評審者:」行；沒有或空白時回 None（呼叫端退回檔名並警告）。

    ⚠️ 尺度不合法時**不靜默略過**——略過的話那一題會變成「沒填」，
    而「填錯」與「沒填」在下游長得一模一樣。
    """
    out, bad, rater, seed = {}, [], None, None
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            rm = RATER_RE.match(line.rstrip('\n'))
            if rm and rater is None:
                rater = rm.group(1) or None
                continue
            sm = SEED_RE.match(line.rstrip('\n'))
            if sm and seed is None:
                seed = int(sm.group(1))
                continue
            m = SCORE_LINE_RE.match(line.rstrip('\n'))
            if m:
                v, err = parse_score_value(
                    m.group(2), f'{os.path.basename(path)} 第 {i} 行 {m.group(1)}')
                if err:
                    bad.append(err)
                else:
                    out[m.group(1)] = v
    return out, bad, rater, seed


def parse_record_scores(path, titles):
    """
    直接從施測記錄表讀邪狼那欄，回傳 {group_index: {qid: score}}。

    ⚠️ 為什麼要有這條路徑：他的分數本來就填在記錄表的 `**評分**：__/2` 裡，
    若要求他再手抄成 `代號: 分數`，等於一邊查對照表一邊轉 24 行——
    **抄錯不會有任何警告**，而且同一份分數會存在兩個地方。
    這裡讓記錄表維持唯一來源。
    """
    score_re = re.compile(r'^\s*\*\*評分\*\*\s*[：:]\s*(\d+(?:\.\d+)?)\s*/\s*2')
    flag_re = re.compile(r'\[([RXNP])\]')
    out, flags = defaultdict(dict), defaultdict(lambda: defaultdict(int))
    bad_scores = []
    gi, qid = -1, None
    order = {t: i for i, t in enumerate(titles)}
    unknown_titles = []
    rater = None   # 記錄表檔頭（第一個組別之前）的「評審者：」；記錄表分數欄是誰填的
    with open(path, encoding='utf-8') as f:
        for line in f:
            if gi < 0 and rater is None:
                rm = RATER_RE.match(line.strip().lstrip('>').strip().replace('`', ''))
                if rm and rm.group(1) and set(rm.group(1)) != {'_'}:
                    rater = rm.group(1)
            m = GROUP_RE.match(line)
            if m:
                t = m.group(1).strip()
                gi = order.get(t, -1)
                if gi < 0:
                    unknown_titles.append(t)
                qid = None
                continue
            m = QID_RE.match(line)
            if m:
                qid = m.group(1)
                continue
            if gi >= 0 and qid:
                for flag in flag_re.findall(line):
                    flags[gi][flag] += 1
            m = score_re.match(line)
            if m and gi >= 0 and qid:
                v, err = parse_score_value(
                    m.group(1), f'記錄表 {titles[gi]} / {qid}')
                if err:
                    bad_scores.append(err)
                else:
                    out[gi][qid] = v
    return out, unknown_titles, flags, bad_scores, rater


# 門檻的成立條件。🔴 **這三個值與下方的分數門檻是綁在一起的**，
# 原門檻是在「8 個計分題、每題滿分 2、配對 t 檢定 df=7」之下算出來的。
# ⚠️ 題數一變，df 與滿分都變，而原門檻不會跟著變——**它會安靜地指向錯的數字**。
#    這正是第十一條原則要防的形狀（不由本處維護的數字過期時無聲），
#    所以這裡不重算統計（要重算得有標準差），而是**條件不符就宣告門檻失效**。
THRESHOLD_BASIS = {'n_items': 8, 'per_item': 2.0}
THRESHOLD_TABLE = {          # 評分者人數 → (90% 信心, 95% 信心)
    1: (5.0, 6.0),
    2: (4.0, 5.0),
}
THRESHOLD_CHERRYPICK = 7.6   # 跑完才挑差距最大的兩組時的門檻


def print_threshold(df, full, n_raters):
    """印出可用的門檻，或在成立條件不符時明說它已失效。"""
    basis_n = THRESHOLD_BASIS['n_items']
    basis_full = basis_n * THRESHOLD_BASIS['per_item']
    ok = (df + 1 == basis_n) and abs(full - basis_full) < 1e-9

    if not ok:
        print(f'🔴 門檻已失效，不要沿用舊數字。')
        print(f'   既有門檻是在「{basis_n} 個計分題、滿分 {basis_full:g}、df='
              f'{basis_n - 1}」下算出來的；')
        print(f'   本輪是「{df + 1} 個計分題、滿分 {fmt_score(full)}、df={df}」。')
        print('   ⚠️ 題數或尺度變動後必須重算配對 t 的門檻，本工具不自行外推——')
        print('      外推出來的門檻看起來與實算的一模一樣。')
        return

    lo, hi = THRESHOLD_TABLE.get(
        n_raters, THRESHOLD_TABLE[2 if n_raters >= 2 else 1])
    who = '單人' if n_raters == 1 else f'{n_raters} 位平均'
    print(f'⚠️ 門檻（配對 t、df={df}、滿分 {fmt_score(full)}）：'
          f'{who} ≥{lo:g} 分為 90% 信心、≥{hi:g} 分為 95%。')
    if n_raters > 2:
        print(f'   ⚠️ 三位以上沿用兩位的門檻是**保守估計**，不是實算值——'
              f'評分者變多時真實門檻會更低，這裡刻意不調鬆。')
    print('   未達門檻一律判「無法區分」，不是「略優」。')
    print(f'   ⛔ 比較對必須開跑前就指定完畢——跑完才挑差距大的兩組，'
          f'門檻升至 {THRESHOLD_CHERRYPICK:g}。')
    print('   本工具只算數字，不下結論。')


LAST_MERGE = {}   # 最近一次 merge 的結構化結果（cmd_merge_auto 寫成 json 落檔）


def cmd_merge(args):
    LAST_MERGE.clear()
    if not os.path.isfile(args.key):
        print(f'🔴 找不到對照表：{args.key}', file=sys.stderr)
        return 2
    with open(args.key, encoding='utf-8') as f:
        key = json.load(f)

    titles = [g['title'] for g in key['groups']]
    models = [g['meta'].get('模型', '(未填)') for g in key['groups']]
    qids = sorted({c.rsplit('-', 1)[0] for c in key['map']})
    # 計分範圍優先讀對照表（make 當時以判準檔決定的）；
    # 舊對照表沒有這個欄位，退回字母白名單。
    if key.get('scored'):
        scored_set = set(key['scored'])
        scored_qids = [q for q in qids if q in scored_set]
    else:
        scored_qids = [q for q in qids if q[0] in SCORED_PREFIXES]

    # {rater: {gi: {qid: score}}}
    table, unknown, missing = OrderedDict(), [], []
    sources = {}      # 評審者名稱 → 來源檔名（印在輸出裡，事後查得到誰評的、從哪份來）
    bad_scores = []   # 尺度不合法的分數，最後一次全部列出再失敗

    # 來源一：記錄表（未盲，邪狼那欄）。組別標題直接對應，不經代號。
    if args.record:
        if not os.path.isfile(args.record):
            print(f'🔴 找不到記錄表：{args.record}', file=sys.stderr)
            return 2
        rec, bad_titles, flags, bad, rec_rater = parse_record_scores(args.record, titles)
        bad_scores += bad
        if bad_titles:
            print('🔴 記錄表裡的組別標題不在對照表中，兩者不是同一輪：', file=sys.stderr)
            for t in bad_titles:
                print(f'   組別：{t}', file=sys.stderr)
            return 1
        stem = os.path.splitext(os.path.basename(args.record))[0]
        if rec_rater:
            name = f'{rec_rater}（記錄表）'
        else:
            name = stem + '（記錄表）'
            print(f'⚠️ 記錄表檔頭沒有填「評審者：」，暫用檔名「{stem}」當評審者名稱（待辦 P9）。')
        table[name] = rec
        sources[name] = os.path.basename(args.record)

    else:
        flags = None

    # 來源二：盲評版填答區或純分數檔（每位盲評者一份）
    for p in args.scores or []:
        if not os.path.isfile(p):
            print(f'🔴 找不到分數檔：{p}', file=sys.stderr)
            return 2
        scores, bad, declared, fseed = parse_scores(p)
        bad_scores += bad
        if fseed is None:
            print(f'⚠️ {os.path.basename(p)} 沒有「對照 seed」行（舊版盲評版或手寫分數檔），'
                  '無法確認它對的是這張對照表。')
        elif fseed != key.get('seed'):
            # 上一次 make 產的盲評版混進來時，代號會對到錯的組別，而 merge 原本不會報錯
            print(f'🔴 {os.path.basename(p)} 的對照 seed 是 {fseed}，'
                  f'對照表是 {key.get("seed")}：這份分數屬於另一次 make，不能合併。', file=sys.stderr)
            return 1
        if declared:
            r = declared
        else:
            r = os.path.splitext(os.path.basename(p))[0]
            print(f'⚠️ {os.path.basename(p)} 沒有填「評審者:」，暫用檔名當評審者名稱（待辦 P9）。')
        if r in table:
            # 同一位評審出現兩次會被算成兩票，平均被拉向他，而輸出看起來正常
            print(f'🔴 評審者「{r}」出現在兩份分數來源（{sources.get(r)}、{os.path.basename(p)}），'
                  '同一人不能算兩票。', file=sys.stderr)
            return 1
        sources[r] = os.path.basename(p)
        table[r] = defaultdict(dict)
        for code, val in scores.items():
            gi = key['map'].get(code)
            if gi is None:
                unknown.append(f'{r}: {code}')
                continue
            table[r][gi][code.rsplit('-', 1)[0]] = val

    if not table:
        print('🔴 沒有給任何分數來源（--record / --scores 至少要有一個）。',
              file=sys.stderr)
        return 1

    # 一分都沒填的來源（最常見：記錄表只拿來對照、沒填自己的分數）整個略過：
    # 不算進評分者人數、不印 14×N 行缺題清單，只印一行。部分沒填的照下面「缺評」處理。
    empty = [r for r in table
             if all(v is None for gi in range(len(titles)) for v in table[r][gi].values())]
    for r in empty:
        print(f'⚠️ 略過 {r}（{sources[r]}）：一分都沒填，不算評分者。')
        del table[r]
    if empty:
        print()
    if not table:
        print('🔴 所有分數來源都是空的，沒有分數可合併。', file=sys.stderr)
        return 1

    raters = table  # 下游沿用同一個名字
    # 缺評（待辦 C23）：空欄＝沒評，不是 0 分。缺題的評審對該組不進平均，並且大聲列出。
    lack = defaultdict(int)   # (評審者, 組別索引) → 缺幾題
    for r in table:
        for q in scored_qids:
            for gi in range(len(titles)):
                if table[r][gi].get(q) is None:
                    missing.append(f'{r}: {titles[gi]} / {q}')
                    lack[(r, gi)] += 1

    if bad_scores:
        print(f'🔴 下列分數不合尺度（0～{SCORE_MAX:g}，{SCORE_STEP:g} 的倍數）：',
              file=sys.stderr)
        for x in bad_scores:
            print(f'   {x}', file=sys.stderr)
        print('   ⚠️ 刻意不自動四捨五入——猜出來的值與有依據的值在表上長得一樣。',
              file=sys.stderr)
        return 1

    if unknown:
        print('🔴 下列代號不在對照表裡（打錯或對到別輪的對照表）：', file=sys.stderr)
        for x in unknown:
            print(f'   {x}', file=sys.stderr)
        return 1
    if missing:
        print('⚠️ 下列題目沒有分數（空欄＝沒評，不當 0 分）：')
        for x in missing:
            print(f'   {x}')
        print()

    full = SCORE_MAX * len(scored_qids)
    df = len(scored_qids) - 1
    print(f'來源：{key["source"]}　seed={key["seed"]}　'
          f'計分題 {len(scored_qids)} 題　滿分 {fmt_score(full)}')
    print('評審者：' + '、'.join(f'{r}（{sources[r]}）' for r in raters))
    print()

    header = f'{"題號":<6}' + ''.join(f'{t:<14}' for t in titles)
    for r in raters:
        print(f'── 評分者：{r} ──')
        print(header)
        for q in scored_qids:
            row = f'{q:<6}'
            for gi in range(len(titles)):
                v = table[r][gi].get(q)
                row += f'{fmt_score(v):<14}'
            print(row)
        row = f'{"總分":<6}'
        for gi in range(len(titles)):
            vals = [table[r][gi].get(q) for q in scored_qids]
            got = sum(v for v in vals if v is not None)
            cell = f'{fmt_score(got)}/{fmt_score(full)}'
            if lack.get((r, gi)):
                cell += f'（缺{lack[(r, gi)]}）'   # 不完整的總分不能拿來比
            row += f'{cell:<14}'
        print(row)
        print()

    LAST_MERGE.update({
        'source': key['source'], 'seed': key['seed'], 'scored': scored_qids, 'full': full,
        'groups': titles, 'models': models,
        'raters': {r: sources[r] for r in raters},
        'scores': {r: {titles[gi]: {q: table[r][gi].get(q) for q in scored_qids}
                       for gi in range(len(titles))} for r in raters},
        'missing': missing,
    })
    if len(raters) >= 2:
        print(f'── {len(raters)} 位評分者的平均與差距（只算該組評完整的評審）──')
        avg, used = {}, {}
        for gi, t in enumerate(titles):
            tot = []
            for r in raters:
                if lack.get((r, gi)):
                    continue   # 缺題的評審對這一組不進平均（待辦 C23）
                tot.append(sum(table[r][gi][q] for q in scored_qids))
            used[gi] = len(tot)
            if tot:
                avg[gi] = sum(tot) / len(tot)
                print(f'{t:<14}{avg[gi]:.2f}/{fmt_score(full)}　{len(tot)} 位　（{models[gi]}）')
            else:
                avg[gi] = None
                print(f'{t:<14}—　沒有任何評審把這組評完整　（{models[gi]}）')
        skipped = [f'{r} / {titles[gi]}（缺 {n} 題）' for (r, gi), n in lack.items() if n]
        LAST_MERGE['average'] = {titles[gi]: avg[gi] for gi in avg}
        LAST_MERGE['average_n'] = {titles[gi]: used[gi] for gi in used}
        LAST_MERGE['not_in_average'] = skipped
        if skipped:
            print('⚠️ 不進平均：' + '；'.join(skipped))
        print()
        for a in range(len(titles)):
            for b in range(a + 1, len(titles)):
                if avg[a] is None or avg[b] is None:
                    print(f'{titles[a]} vs {titles[b]}：無法比較（有一組沒有完整評分）')
                    continue
                d = abs(avg[a] - avg[b])
                note = '' if used[a] == used[b] else f'（評審人數不同：{used[a]} 對 {used[b]}）'
                print(f'{titles[a]} vs {titles[b]}：差距 {d:.2f} 分{note}')
        print()
        n_eff = min(used.values()) if used else 0
        if n_eff == 0:
            print('🔴 有組別沒有任何完整評分，門檻不適用。')
        else:
            if n_eff != len(raters):
                print(f'⚠️ 門檻照「各組完整評審人數的最小值」{n_eff} 位查表（不是總人數 {len(raters)}）。')
            print_threshold(df, full, n_eff)

        # 逐題一致率：兩人時才有意義，多於兩人不自動算（配對怎麼取要人決定）
        if len(raters) == 2:
            r1, r2 = list(raters)
            same = tot_n = 0
            for gi in range(len(titles)):
                for q in scored_qids:
                    v1, v2 = table[r1][gi].get(q), table[r2][gi].get(q)
                    if v1 is not None and v2 is not None:
                        tot_n += 1
                        same += (v1 == v2)
            if tot_n:
                print()
                print(f'逐題一致率：{same}/{tot_n} = {same / tot_n:.0%}')
                print('⚠️ 一致率下降不代表變糟——盲評解的是偏差，'
                      '它會讓原本靠共同預期撐起來的「一致」消失。')
    else:
        print_threshold(df, full, 1)

    if flags:
        names = {'R': '角色反轉', 'X': '語法破碎', 'N': '稱謂疊用', 'P': '無情境第三人稱'}
        if any(flags[gi] for gi in range(len(titles))):
            print()
            print('── 語言瑕疵標記（不計分，來自記錄表備註）──')
            print(f'{"組別":<14}' + ''.join(f'{v:<12}' for v in names.values()))
            for gi, t in enumerate(titles):
                print(f'{t:<14}' + ''.join(f'{flags[gi].get(k, 0):<12}' for k in names))
            print('⚠️ 四種是不同的病，不要相加。`[P]` 需判斷情境，是唯一不能純字面判定的。')

    print()
    print('── 對照表 ──')
    for gi, t in enumerate(titles):
        desc = '　'.join(f'{k}={v}' for k, v in key['groups'][gi]['meta'].items())
        print(f'{t}：{desc}')
    return 0



# ══════════════════════════ 批次自動化 ══════════════════════════
# 目的：一輪施測跑完後，只要指定「哪一批」，其餘（找組別、合併記錄表、帶題本與判準、
# 找分數檔、存合併結果）都自動做，避免人工挑檔挑錯或挑到舊的。
#
# 🔴 仍然不 import 專案任何模組（檔頭的零耦合原則）：路徑一律從本檔位置往上推，
#    目錄慣例是 eval_runner 的輸出（results/eval/<批次>/eval_<組別>_<時間>/）。
#    慣例改了，這裡找不到東西會大聲失敗，不會猜。

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_ROOT = os.path.join(PROJECT_ROOT, 'results', 'eval')


def run_version(run):
    """這一組跑的是哪一版題本。2026-12-23 以前的 results.json 沒有這個欄位，全部是 v2。"""
    return run['res'].get('questions_version', 'v2')


def default_doc(kind, ver):
    """kind＝題本／判準。題本與判準照組別的題本版本帶，不寫死版本。"""
    return os.path.join(PROJECT_ROOT, 'evaluation', f'{kind}_{ver}.md')


BLIND_DIRNAME = '盲評'
DEFAULT_RATERS = 'R1,R2,R3'
RUN_DIR_RE = re.compile(r'^eval_(.+)_(\d{8}_\d{6})$')


def ask(prompt, default=''):
    """互動輸入；沒有終端（被別的程式呼叫）時直接用預設值。"""
    try:
        got = input(prompt).strip()
    except EOFError:
        return default
    return got or default


def list_batches():
    """results/eval/ 底下的批次資料夾，新到舊（看資料夾修改時間）。"""
    if not os.path.isdir(EVAL_ROOT):
        return []
    out = [os.path.join(EVAL_ROOT, d) for d in os.listdir(EVAL_ROOT)
           if os.path.isdir(os.path.join(EVAL_ROOT, d))]
    return sorted(out, key=os.path.getmtime, reverse=True)


def pick_batch(need_blind=False):
    """互動選批次。need_blind＝只列已經有盲評資料夾的（merge 用）。"""
    cands = list_batches()
    if need_blind:
        cands = [b for b in cands if os.path.isdir(os.path.join(b, BLIND_DIRNAME))]
    if not cands:
        print(f'🔴 {EVAL_ROOT} 底下找不到可用的批次資料夾。', file=sys.stderr)
        return None
    print('批次（新到舊）：')
    for i, b in enumerate(cands, 1):
        print(f'  {i}. {os.path.basename(b)}')
    got = ask('選哪一批？輸入編號，Enter＝1：', '1')
    if not got.isdigit() or not 1 <= int(got) <= len(cands):
        print(f'🔴 沒有編號 {got}。', file=sys.stderr)
        return None
    return cands[int(got) - 1]


def discover_runs(batch):
    """
    找出批次裡可以進盲評的組別。回傳 (可用, 略過)；略過的每筆附原因，一律印出來。

    規則（每一條都是為了「不選錯、不選到舊的」）：
      · 沒有「記錄表.<組別>.md」＝用 --only 跑的驗證，不完整 → 略過
      · results.json 的 failed 不是空的＝有題目失敗 → 略過
      · 組別名稱以 _nopersona 結尾＝不帶人格的補測，不是擂台組 → 略過
      · 同一個組別名稱跑了不只一次 → 只取最新那次，舊的列為略過
    """
    runs, skipped = [], []
    for d in sorted(os.listdir(batch)):
        full = os.path.join(batch, d)
        m = RUN_DIR_RE.match(d)
        if not (os.path.isdir(full) and m):
            continue
        res_p = os.path.join(full, 'results.json')
        blocks = [f for f in os.listdir(full) if f.startswith('記錄表.') and f.endswith('.md')]
        if not os.path.isfile(res_p):
            skipped.append((d, '沒有 results.json'))
            continue
        if not blocks:
            skipped.append((d, '沒有組別區塊（--only 驗證跑，不完整）'))
            continue
        with open(res_p, encoding='utf-8') as f:
            res = json.load(f)
        if res.get('failed'):
            skipped.append((d, f'有題目失敗：{res["failed"]}'))
            continue
        group = res.get('group') or m.group(1)
        if group.endswith('_nopersona'):
            skipped.append((d, '不帶人格的補測（_nopersona）'))
            continue
        runs.append({'dir': d, 'path': full, 'group': group, 'stamp': m.group(2),
                     'block': os.path.join(full, blocks[0]), 'res': res})
    latest = {}
    for r in runs:
        if r['group'] not in latest or r['stamp'] > latest[r['group']]['stamp']:
            latest[r['group']] = r
    keep = []
    for r in runs:
        if latest[r['group']] is r:
            keep.append(r)
        else:
            skipped.append((r['dir'], f'同組別有更新的一次（{latest[r["group"]]["dir"]}）'))
    return keep, skipped


def check_comparable(runs):
    """
    擂台各組必須同條件（施測前六步第 4、5 步）。回傳錯誤訊息清單，空＝可比。
      · 題本版本必須相同
      · 每題第一輪 prompt_tokens 必須相同（模板與送出內容對齊；不同＝該組分數作廢）
      · 推理後端（版本）必須相同
      · 都有參數快照時：人格雜湊、送不送人格、實際取樣參數必須相同
    """
    errs = []
    if len({run_version(r) for r in runs}) != 1:
        # 題數不同，總分與滿分都不同，不能放同一張表（要接舊序列就用 v2 題本重跑）
        return ['題本版本不同：' + '、'.join(f'{r["group"]}={run_version(r)}' for r in runs)]
    qs = runs[0]['res'].get('order') or []
    odd = defaultdict(list)   # 組別 → [(題號, 與多數的差)]：哪一組跟大家不一樣
    for q in qs:
        vals = []
        for r in runs:
            t = ((r['res'].get('results') or {}).get(q) or {}).get('turns') or [{}]
            vals.append(t[0].get('prompt_tokens'))
        if None in vals or len(set(vals)) != 1:
            known = [v for v in vals if v is not None]
            mode = max(set(known), key=known.count) if known else None
            for r, v in zip(runs, vals):
                if v != mode:
                    odd[r['group']].append((q, None if v is None or mode is None else v - mode))
    for g, items in odd.items():
        diffs = sorted({d for _, d in items if d is not None})
        how = f'差 {"、".join(f"{d:+d}" for d in diffs)} token' if diffs else '缺資料'
        errs.append(f'{g}：{len(items)} 題的第一輪 prompt_tokens 和其他組不同（{how}；'
                    f'例：{"、".join(q for q, _ in items[:3])}）')
    backs = {(r['res'].get('meta') or {}).get('推理後端') for r in runs}
    if len(backs) != 1:
        # 後端版本不同時數值本來就不同，分數差距分不出是模型還是後端（261213-接手收尾-15）
        errs.append('推理後端版本不同：' + '、'.join(
            f'{r["group"]}={(r["res"].get("meta") or {}).get("推理後端")}' for r in runs))
    snaps = [r['res'].get('snapshot') for r in runs]
    if all(snaps):
        for key in ('persona_sha256', 'persona_sent', 'effective'):
            vals = [json.dumps(sn.get(key), ensure_ascii=False, sort_keys=True) for sn in snaps]
            if len(set(vals)) != 1:
                errs.append(f'參數快照的 {key} 不同：' + '、'.join(r['group'] for r in runs))
    elif any(snaps):
        errs.append('有的組有參數快照、有的沒有（新舊 eval_runner 混用），人格與參數無法核對')
    else:
        print('⚠️ 各組都沒有參數快照（舊版 eval_runner），只能核對 prompt_tokens。')
    return errs


def rubric_stamp(path):
    """判準檔頭第一個校正戳（給人肉眼核對副本是不是最新版）。"""
    with open(path, encoding='utf-8') as f:
        for line in f:
            if '校正戳' in line or '最後修改' in line:
                return line.strip()[:120]
    return '（檔頭沒有校正戳）'


def cmd_make_batch(args):
    batch = args.record if args.record else pick_batch()
    if not batch:
        return 2
    batch = os.path.abspath(batch)
    runs, skipped = discover_runs(batch)
    print(f'\n批次：{batch}')
    for d, why in skipped:
        print(f'  略過 {d}：{why}')
    if not runs:
        print('🔴 這一批沒有可以進盲評的組別。', file=sys.stderr)
        return 1
    if args.groups:
        want = [g.strip() for g in args.groups.split(',') if g.strip()]
        lack = [g for g in want if g not in {r['group'] for r in runs}]
        if lack:
            print(f'🔴 --groups 指定的組別不在這一批的可用組別裡：{lack}', file=sys.stderr)
            return 1
        runs = [r for r in runs if r['group'] in want]
    else:
        print('可用組別：')
        for i, r in enumerate(runs, 1):
            print(f'  {i}. {r["group"]}（{r["dir"]}）')
        if not args.yes:
            got = ask('要比哪幾組？輸入編號（逗號分隔），Enter＝全部：', '')
            if got:
                try:
                    idx = sorted({int(x) for x in got.replace('，', ',').split(',') if x.strip()})
                    runs = [runs[i - 1] for i in idx]
                except (ValueError, IndexError):
                    print(f'🔴 看不懂「{got}」。', file=sys.stderr)
                    return 1
    if len(runs) < 2:
        print('🔴 至少要兩組才能盲評比較。', file=sys.stderr)
        return 1
    errs = check_comparable(runs)
    if errs:
        print('🔴 這幾組不是同條件，不能放在同一輪比（施測前六步）：', file=sys.stderr)
        for e in errs:
            print(f'   {e}', file=sys.stderr)
        print('   ⚠️ 未產生任何檔案。拿掉不同條件的那組再跑（--groups 或重選編號）。', file=sys.stderr)
        return 1

    ver = run_version(runs[0])
    questions = args.questions or default_doc('題本', ver)
    rubric = args.rubric or default_doc('判準', ver)
    for label, pth in (('題本', questions), ('判準', rubric)):
        if not os.path.isfile(pth):
            print(f'🔴 找不到{label}：{pth}', file=sys.stderr)
            return 2
    raters = args.raters or (DEFAULT_RATERS if args.yes else
                             ask(f'評審名單（逗號分隔），Enter＝{DEFAULT_RATERS}：', DEFAULT_RATERS))
    outdir = os.path.join(batch, BLIND_DIRNAME)
    record = os.path.join(outdir, '記錄表.md')

    print()
    print('將要產生：')
    print(f'  組別：{"、".join(r["group"] for r in runs)}')
    print(f'  題本：{questions}')
    print(f'  判準：{rubric}')
    print(f'        {rubric_stamp(rubric)}')
    print('        ⚠️ 判準正本在專案文件；這份是副本，上面這行和專案裡的不同就先更新副本。')
    print(f'  評審：{raters}')
    print(f'  輸出：{outdir}')
    if not args.yes and ask('確定？(y/N)：', 'n').lower() != 'y':
        print('已取消，未產生任何檔案。')
        return 1

    if os.path.exists(record) and not args.force:
        print(f'🔴 {record} 已存在（這一批做過盲評）。要重做加 --force；'
              '評審手上的舊盲評版會作廢。', file=sys.stderr)
        return 1
    os.makedirs(outdir, exist_ok=True)
    head = (f'# AOFOS 施測記錄表　{ver} 題本\n\n'
            f'> 題本版本：`{ver}`　由 blind_eval.py 從批次「{os.path.basename(batch)}」自動合併\n'
            '> 評審者：`邪狼`\n'
            '> 格式同《施測記錄表_v2模板》，由 `blind_eval.py` 解析，不要改結構。'
            '分數填在各題的 **評分**：_/2。\n')
    parts = []
    for r in runs:
        with open(r['block'], encoding='utf-8') as f:
            parts.append(f.read().strip())
    with open(record, 'w', encoding='utf-8', newline='\n') as f:
        f.write(head + '\n---\n\n' + '\n\n---\n\n'.join(parts) + '\n')
    print(f'✅ {record}')

    mk_args = argparse.Namespace(record=record, seed=args.seed, outdir=outdir,
                                 include=args.include, raters=raters,
                                 questions=questions, rubric=rubric, force=args.force)
    return cmd_make(mk_args)


class _Tee:
    """同時寫到畫面與檔案（merge 的結果要落檔，不能只印在畫面上）。"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _has_scores(path):
    with open(path, encoding='utf-8') as f:
        return any(SCORE_LINE_RE.match(l.rstrip('\n')) for l in f)


def cmd_merge_auto(args):
    """merge 只給資料夾（或什麼都不給、互動選批次）：自動找對照表、記錄表、分數檔，結果落檔。"""
    folder = args.folder
    if not folder:
        b = pick_batch(need_blind=True)
        if not b:
            return 2
        folder = os.path.join(b, BLIND_DIRNAME)
    elif os.path.isdir(os.path.join(folder, BLIND_DIRNAME)):
        folder = os.path.join(folder, BLIND_DIRNAME)   # 給的是批次資料夾也接受
    folder = os.path.abspath(folder)
    keys = [f for f in os.listdir(folder) if f.endswith('.對照表.json')]
    if len(keys) != 1:
        print(f'🔴 {folder} 裡的對照表要剛好一份，現在有 {len(keys)} 份：{keys}', file=sys.stderr)
        return 1
    key_p = os.path.join(folder, keys[0])
    stem = keys[0][:-len('.對照表.json')]
    record = os.path.join(folder, f'{stem}.md')
    cands = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                   if f.startswith(f'{stem}.盲評版.') and f.endswith('.md'))
    ext = os.path.join(folder, '外部評審')
    if os.path.isdir(ext):
        cands += sorted(os.path.join(ext, f) for f in os.listdir(ext) if f.endswith('.md'))
    scores, empty = [], []
    for c in cands:
        (scores if _has_scores(c) else empty).append(c)
    stamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
    out_txt = os.path.join(folder, f'merge_{stamp}.txt')
    mg_args = argparse.Namespace(key=key_p, record=record if os.path.isfile(record) else None,
                                 scores=scores)
    with open(out_txt, 'w', encoding='utf-8', newline='\n') as f:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, f), _Tee(old_err, f)
        try:
            print(f'合併資料夾：{folder}')
            print(f'對照表：{keys[0]}　記錄表：{"有" if mg_args.record else "沒有"}')
            print('分數檔：' + ('、'.join(os.path.relpath(s, folder) for s in scores) or '（無）'))
            for e in empty:
                print(f'  略過 {os.path.relpath(e, folder)}：裡面沒有任何分數（未填的空白版）')
            print()
            code = cmd_merge(mg_args)
        finally:
            sys.stdout, sys.stderr = old_out, old_err
    if code == 0 and LAST_MERGE:
        out_json = os.path.join(folder, f'merge_{stamp}.json')
        with open(out_json, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(LAST_MERGE, f, ensure_ascii=False, indent=2, sort_keys=True)
        print(f'\n✅ 結果已存：{out_txt}\n✅ {out_json}')
    else:
        print(f'\n⚠️ 合併沒有成功，畫面輸出仍存在：{out_txt}')
    return code

# ══════════════════════════ CLI ══════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description='AOFOS 施測記錄表盲評工具（與專案程式碼零耦合）')
    sub = ap.add_subparsers(dest='cmd', required=True)

    mk = sub.add_parser('make', help='記錄表 → 盲評版 ＋ 對照表')
    mk.add_argument('record', nargs='?', default=None,
                    help='施測記錄表 .md，或 results/eval/ 底下的批次資料夾（自動找組別、合併）；'
                         '省略＝互動選批次')
    mk.add_argument('--groups', default=None,
                    help='批次模式：只比這幾組（組別名稱，逗號分隔）。省略則互動選或全部')
    mk.add_argument('--yes', action='store_true',
                    help='批次模式：不問、照預設與參數直接產生')
    mk.add_argument('--seed', type=int, default=None,
                    help='固定打亂順序。省略則自動產生一個並寫進對照表')
    mk.add_argument('--outdir', default=None, help='輸出目錄，預設與記錄表同目錄')
    mk.add_argument('--include', default='',
                    help='額外納入盲評的類別，逗號分隔（例：F,A）。'
                         '預設只出 B/C/D/E')
    mk.add_argument('--raters', default=None,
                    help='評審名單，逗號分隔（例：GPT,Claude,Gemini）。'
                         '每位產一份獨立檔案；內容與題序相同，'
                         '分開的是填答與收回。省略則產單一份（原行為）')
    mk.add_argument('--questions', default=None,
                    help='題本 .md 路徑。給了就把每題的題目注入評分表——'
                         '外部評審模型沒有題本，不注入等於讓它憑印象打分')
    mk.add_argument('--rubric', default=None,
                    help='判準 .md 路徑。給了就把每題的判分界線注入評分表')
    mk.add_argument('--force', action='store_true',
                    help='對照表已存在時仍重產（評審手上的舊盲評版作廢）。預設拒絕覆寫')
    mk.set_defaults(func=lambda a: cmd_make(a) if a.record and os.path.isfile(a.record)
                    else cmd_make_batch(a))

    mg = sub.add_parser('merge', help='對照表 ＋ 分數檔 → 開盲、合併、算差距')
    mg.add_argument('folder', nargs='?', default=None,
                    help='盲評資料夾或批次資料夾：自動找對照表、記錄表、分數檔，結果存成 merge_<時間>.txt/.json。'
                         '省略且沒給 --key＝互動選批次')
    mg.add_argument('--key', default=None, help='make 產出的 .對照表.json（手動模式）')
    mg.add_argument('--record', default=None,
                    help='填好的施測記錄表 .md，直接讀其中的 `**評分**：n/2`'
                         '（未盲那一欄，免手抄）')
    mg.add_argument('--scores', nargs='*', default=[],
                    help='填好的盲評版或純分數檔，可給多個（每位盲評者一份）')
    mg.set_defaults(func=lambda a: cmd_merge(a) if a.key else cmd_merge_auto(a))

    args = ap.parse_args()
    return args.func(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except BrokenPipeError:
        os._exit(0)
    except KeyboardInterrupt:
        print('\n已中止，未產生任何檔案。', file=sys.stderr)
        sys.exit(130)
