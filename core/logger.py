# core/logger.py
# 統一 Logging 系統 — 所有模組從這裡取得 logger；並提供延遲量測工具 timed()
# 對外：
#   setup_logger(name)    取得 logger（終端＋檔案；所有 logger 共用一個檔案 handler）
#   timed(...)            包一段程式量耗時，寫 [TIMING] log 與 timing-*.jsonl
#   set_turn()／current_turn()  每行 log 帶上的輪號（core/turn_log.py 設）
#   set_console_writer()  log 印到哪個終端出口（core/console.py 登記；工具改回自己的視窗）
#   redirect_log_dir()    工具確定執行資料夾後，把整個行程的檔案 log 改寫到那裡（tools/chat_probe）

import json
import logging
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime

import colorlog

from config import LOG_PATHS, TIMING_CONFIG

# 日常紀錄的位置：路徑正本是 config.LOG_PATHS（紀錄與測試結果怎麼分，見 config.py 該段）。
# AOFOS_LOG_DIR：子行程用的覆寫——tools/eval_runner 每題開的行程設成該題資料夾，施測流量不混進日常 log。
# 同一個行程裡要改寫到別處（工具確定了自己的執行資料夾之後）用 redirect_log_dir()。
LOG_DIR = os.environ.get("AOFOS_LOG_DIR") or LOG_PATHS["daily"]
LOG_LEVEL = logging.DEBUG

# ── 場次與輪號（待辦 C24）──────────────────────────────────────
# 一個行程＝一場。場次編號＝程式名-啟動時分秒（例 main-224540、selftest-190735）：每行 log、
# timing／turns／params 紀錄都帶它，同一天開好幾場、或自測和日常混在同一個檔時，靠它篩出某一場。
# 日期不放進編號：每行開頭本來就有完整日期時間。
# START_DAY：檔名用的日期一律取啟動那天——跑過午夜的那一場整場留在同一組檔（start/log.bat 靠這個跟住）。
_START = datetime.now()
START_DAY = _START.strftime("%Y-%m-%d")


def _prog_name() -> str:
    """程式名：main、chat_probe、memory.selftest、agent.selftest…（專案內的檔用相對路徑、去掉 core.／tools.）。"""
    from config import PROJECT_ROOT
    p = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] not in ("", "-c") else ""
    if not p:
        return "python"
    rel = os.path.relpath(p, PROJECT_ROOT)
    if rel.startswith(".."):
        rel = os.path.basename(p)
    name = os.path.splitext(rel)[0].replace(os.sep, ".").replace("/", ".")
    for pre in ("core.", "tools."):
        if name.startswith(pre):
            name = name[len(pre):]
    return re.sub(r"[^0-9A-Za-z_.]+", "_", name) or "python"


_PROG = _prog_name()
SESSION = f"{_PROG}-{_START:%H%M%S}"

# 輪號只屬於開輪的那條執行緒：背景判斷等其他執行緒同一時間寫的 log 不會被誤標成這一輪。
_TURN = {"thread": None, "n": None}


def set_turn(n: int | None) -> None:
    """本執行緒從現在起的 log 與計時都標第 n 輪；None＝不在輪次中。由 core/turn_log.py 呼叫。"""
    _TURN["thread"] = threading.get_ident() if n is not None else None
    _TURN["n"] = n


def current_turn() -> int | None:
    return _TURN["n"] if _TURN["thread"] == threading.get_ident() else None


def _tag(record: logging.LogRecord) -> bool:
    """每筆 log 補上場次與輪號（給 formatter 用）。永遠回 True（只加欄位、不擋）。"""
    n = current_turn()
    record.session = SESSION
    record.turn = f"t{n}" if n is not None else "-"
    return True

# 所有計時輸出共用同一個 logger，方便單獨調整等級或關閉
_timing_logger = None


class _ConsoleSink:
    """
    所有 logger 的終端 handler 共用這一個 stream；寫入當下才決定去哪、印多少：
    有登記 writer（core/console.py 啟動時登記）就交給它，沒有就寫 stderr；
    level 以下的不印（每個終端 handler 的 filter 看這裡）。預設 DEBUG＝全部印，tools/ 腳本的終端用這個；
    AOFOS 對話視窗登記 writer 時一併給自己的等級（config LOG_CONFIG["dialog_level"]）。

    ⭐ 因為每個 handler 從建立起就指向這裡，之後才建立的 logger（例如第一次 timed()
       才誕生的 TIMING）也自動涵蓋，不必在啟動時回頭改接任何 handler。

    ⚠️ 相依方向刻意是「console 告訴 logger」而非「logger 去 import console」——
       logger 只決定記什麼、什麼格式，輸出到哪裡是終端層的事。
    """

    writer = None
    level = logging.DEBUG

    def passes(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self.level

    def write(self, text: str) -> int:
        w = self.writer
        if w is None:
            sys.stderr.write(text)   # 當下的 sys.stderr，不是 import 時的那個
        else:
            w(text)
        return len(text)

    def flush(self) -> None:
        if self.writer is None:
            sys.stderr.flush()


_CONSOLE_SINK = _ConsoleSink()


def set_console_writer(writer, level: str | None = "DEBUG") -> None:
    """
    登記終端輸出函式（收到的是一筆已格式化、結尾帶換行的 log）與要印的最低等級（None＝都不印）。
    writer 傳 None 還原成 stderr。
    """
    _CONSOLE_SINK.writer = writer
    _CONSOLE_SINK.level = logging.CRITICAL + 1 if level is None else logging.getLevelName(level)


class _SharedFileHandler(logging.FileHandler):
    """所有 logger 共用的這一個檔案 handler（每日一份純文字檔，全部等級）。

    共用一個而不是每個 logger 各開一個：同一個檔只開一次，而且 redirect_log_dir() 改一處就全部改接。
    檔名取啟動那天的日期、之後不換檔：跑過午夜的那一場整場在同一個檔（start/log.bat 靠這個跟住）。
    每個檔第一次真的寫入前，先寫一行「場次開始」：同一個檔裡有好幾場時，從這行分得出每場從哪開始；
    主程式結尾另有「收尾完成」（core/agent/agent.py），只有開始沒有收尾的那一場就是當掉。
    """

    _started: set[str] = set()

    def emit(self, record: logging.LogRecord) -> None:
        if self.baseFilename not in self._started:
            self._started.add(self.baseFilename)
            head = logging.LogRecord("Session", logging.INFO, __file__, 0,
                                     f"場次開始 {SESSION}（pid {os.getpid()}：{' '.join(sys.argv)}）", None, None)
            _tag(head)
            head.turn = "-"
            super().emit(head)
        super().emit(record)

    def retarget(self, path: str) -> None:
        self.acquire()
        try:
            if self.stream is not None:
                self.stream.flush()
                self.stream.close()
                self.stream = None   # 下一筆 emit 時照新路徑開檔（FileHandler 的 delay 行為）
            self.baseFilename = os.path.abspath(path)
        finally:
            self.release()


_FILE_HANDLER: _SharedFileHandler | None = None


def _file_handler() -> _SharedFileHandler:
    global _FILE_HANDLER
    if _FILE_HANDLER is None:
        os.makedirs(LOG_DIR, exist_ok=True)
        _FILE_HANDLER = _SharedFileHandler(
            os.path.join(LOG_DIR, START_DAY + ".log"), encoding="utf-8", delay=True)
        _FILE_HANDLER.setLevel(logging.DEBUG)
        _FILE_HANDLER.addFilter(_tag)
        # 每行：完整日期時間＋[場次 輪號]。只有時分秒時，跨過午夜的那一場看起來像時間倒流（261121-程式審查-01）。
        _FILE_HANDLER.setFormatter(logging.Formatter(
            "%(asctime)s [%(session)s %(turn)s] [%(levelname)s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
    return _FILE_HANDLER


def redirect_log_dir(path: str) -> str:
    """之後的檔案 log 與 timing-*.jsonl 改寫到 path（工具自己的執行資料夾），回傳新的 log 檔路徑。

    已經建立的 logger 一併改接（共用同一個檔案 handler）；改接之前寫的留在原檔。
    用途：tools/chat_probe 這類在同一個行程裡跑正式路徑的工具，確定執行資料夾後呼叫，
    探測流量就不混進日常 log、也不會出現在開著的 AOFOS log 視窗裡（2026-11-21，待辦 C24）。
    """
    global LOG_DIR
    LOG_DIR = path
    os.makedirs(path, exist_ok=True)
    dst = os.path.join(path, START_DAY + ".log")
    _file_handler().retarget(dst)
    return dst


def _add_handlers(logger: logging.Logger) -> None:
    """終端（彩色，經 _ConsoleSink，印多少由它決定）＋ LOG_DIR 每日一份純文字檔（全部，共用一個 handler）。"""
    console_handler = colorlog.StreamHandler(_CONSOLE_SINK)
    console_handler.addFilter(_CONSOLE_SINK.passes)
    console_handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s[%(levelname)s]%(reset)s %(name)s — %(message)s",
        log_colors={
            "DEBUG":    "cyan",
            "INFO":     "green",
            "WARNING":  "yellow",
            "ERROR":    "red",
            "CRITICAL": "bold_red",
        }
    ))

    logger.addHandler(console_handler)
    logger.addHandler(_file_handler())


def setup_logger(name: str) -> logging.Logger:
    """建立並回傳指定名稱的 logger，同時輸出到終端機（彩色）與 LOG_DIR（純文字，每日一份）。"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # 避免重複加 handler

    logger.setLevel(LOG_LEVEL)
    logger.propagate = False  # 不往 root 傳：root 另有自己的 handler（見下方第三方套件），傳上去會印兩次
    _add_handlers(logger)
    return logger


# 第三方套件的 log 與 warnings 也走同一套出口：寫進每日 log 檔，終端印不印同上
# （不再繞過 console 直接寫 stderr、把輸入列推走）。只收 WARNING 以上（root 預設等級）：
# 第三方的 INFO／DEBUG 量大且與本專案無關。⚠️ 進度條（tqdm 等）直接寫 stderr、不經 logging，管不到。
logging.captureWarnings(True)
if not logging.getLogger().handlers:
    _add_handlers(logging.getLogger())


def _get_timing_logger() -> logging.Logger:
    global _timing_logger
    if _timing_logger is None:
        _timing_logger = setup_logger("TIMING")
    return _timing_logger


def _write_timing_jsonl(record: dict) -> None:
    """把單筆計時寫進 LOG_DIR/timing-YYYY-MM-DD.jsonl。失敗不得影響主流程。"""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        path = os.path.join(LOG_DIR, f"timing-{START_DAY}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # 量測工具不得成為新的故障點


@contextmanager
def timed(stage: str, **extra):
    """
    量測一段區塊的耗時。

        with timed("記憶組裝"):
            context = build(...)

        with timed("LLM呼叫", model=self.model):
            response = client.chat.completions.create(...)

    stage 名稱請保持穩定，否則日後無法跨次比較；extra 會一併寫進 jsonl，
    用來標註模型名稱等脈絡。區塊內拋出例外時同樣會記錄（標記 ok=False），
    避免失敗案例從統計中消失。
    """
    if not TIMING_CONFIG.get("enabled", False):
        yield
        return

    t0 = time.perf_counter()
    ok = True
    try:
        yield
    except Exception:
        ok = False
        raise
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        status = "" if ok else " (失敗)"
        _get_timing_logger().info(f"[TIMING] {stage}: {elapsed_ms:.1f}ms{status}")

        if TIMING_CONFIG.get("jsonl", False):
            record = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "session": SESSION,
                "turn": current_turn(),   # 不在輪次中（啟動、背景判斷等）＝null
                "stage": stage,
                "ms": round(elapsed_ms, 1),
                "ok": ok,
            }
            record.update(extra)
            _write_timing_jsonl(record)