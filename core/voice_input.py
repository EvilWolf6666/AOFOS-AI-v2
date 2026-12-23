# core/voice_input.py
# 語音輸入模組 — 麥克風收音 + VAD 偵測 + Whisper 辨識
# 對外：VoiceInput().listen() 收一句話、回傳辨識文字（沒聽到＝空字串、按 ESC＝None）；close() 釋放麥克風。
# 由 core/producers/user_input.py 的讀取執行緒在語音模式呼叫（Agent 建立；模型載不起來就留在文字模式）。
# 參數全在 config.VOICE_CONFIG（Whisper 模型、VAD 門檻、RMS 閘門、靜音秒數）。

import threading

# ⚠️ config 必須排在重量套件之前：faster_whisper 會連帶 import huggingface_hub，
#    而後者在 import 當下就讀 HF_HUB_OFFLINE（config 開頭設定，見 main.py 開頭）。
from config import VOICE_CONFIG
from core import console
from core.logger import setup_logger, timed

import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel

try:
    import msvcrt   # Windows 終端的按鍵緩衝
except ImportError:  # 非 Windows
    msvcrt = None

logger = setup_logger("VoiceInput")

SAMPLE_RATE = VOICE_CONFIG["sample_rate"]
CHANNELS = VOICE_CONFIG["channels"]
VAD_THRESHOLD = VOICE_CONFIG["vad_threshold"]
SILENCE_DURATION = VOICE_CONFIG["silence_duration"]
RMS_GATE = VOICE_CONFIG["rms_gate"]
CHUNK_SIZE = VOICE_CONFIG["chunk_size"]
DEBUG_PRINT_RMS = VOICE_CONFIG["debug_print_rms"]

_ESC = "\x1b"


def _drain_keys() -> bool:
    """讀光終端按鍵緩衝，回傳其中有沒有 ESC。

    ⚠️ 讀的是本終端的輸入緩衝，只有終端視窗在前景時按鍵才會進來。不要改成全域鍵盤 hook
       （pynput 之類）：那會讓在遊戲或其他程式裡按 ESC 也退出語音模式。
    """
    if msvcrt is None:
        return False
    hit = False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):   # 方向鍵等特殊鍵是兩碼，第二碼一起讀掉
            msvcrt.getwch()
        elif ch == _ESC:
            hit = True
    return hit


class VoiceInput:
    def __init__(self, model_size: str = VOICE_CONFIG["whisper_model"], language: str = "zh"):
        console.emit("[語音模型載入中…]")
        logger.info(f"載入 Whisper 模型（{model_size}）")
        with timed("Whisper載入", model=model_size):
            self.whisper = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8"
            )
        self.model_size = model_size
        self.language = language

        logger.info("載入 Silero VAD 模型")
        self.vad_model, self.vad_utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
        )
        (self.get_speech_timestamps,
         self.save_audio,
         self.read_audio,
         self.VADIterator,
         self.collect_chunks) = self.vad_utils

        self._stop = threading.Event()   # close() 用：讓進行中的 listen() 在下一個音框結束

        if msvcrt is None:
            logger.warning("非 Windows 終端：ESC 退出語音模式不可用（說 quit 或 Ctrl+C 結束）")
        console.emit("[語音準備完成，可以開始說話（在本視窗按 ESC 回到文字模式）]\n")

    def listen(self) -> str | None:
        """
        收音、偵測語音、靜音超過 SILENCE_DURATION 秒後停止並回傳辨識文字（沒聽到東西＝空字串）。
        使用者在本視窗按 ESC ⇒ 回傳 None（由呼叫端決定後續，見 core/producers/user_input.py）。
        """
        console.emit("🎙 聆聽中...（按 ESC 可退出語音模式）")

        self.vad_model.reset_states()  # ⚠️ 必須重置，否則上一輪殘留狀態會污染本輪判斷
        _drain_keys()                  # 她說話期間按的鍵不算（與上一輪的退出旗標同理）

        chunk_size = CHUNK_SIZE
        audio_buffer = []
        silence_chunks = 0
        silence_limit = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
        is_speaking = False

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32") as stream:
            while True:
                if self._stop.is_set():
                    return ""
                if _drain_keys():
                    console.emit("\n⏹ 偵測到退出鍵，結束語音模式聆聽。")
                    return None

                chunk, _ = stream.read(chunk_size)
                chunk_mono = chunk[:, 0] if chunk.ndim > 1 else chunk.flatten()
                tensor = torch.from_numpy(chunk_mono)

                rms = float(torch.sqrt(torch.mean(tensor ** 2)))
                if DEBUG_PRINT_RMS:
                    logger.debug(f"rms={rms:.4f}")   # 校準用，看 log 視窗

                # 先用音量門檻過濾底噪，未過門檻不送進 VAD（省一次模型推論）
                if rms < RMS_GATE:
                    if is_speaking:
                        silence_chunks += 1
                        if silence_chunks >= silence_limit:
                            break
                    continue

                confidence = self.vad_model(tensor, SAMPLE_RATE).item()

                if confidence > VAD_THRESHOLD:
                    is_speaking = True
                    silence_chunks = 0
                    audio_buffer.append(chunk_mono)
                elif is_speaking:
                    audio_buffer.append(chunk_mono)
                    silence_chunks += 1
                    if silence_chunks >= silence_limit:
                        break  # 靜音夠久，判定說話結束

        if not audio_buffer:
            return ""

        audio_np = np.concatenate(audio_buffer)
        audio_s = len(audio_np) / SAMPLE_RATE
        # ⚠️ transcribe() 回傳的是產生器，真正的辨識發生在逐段取值（list）時——計時要包到 list
        with timed("語音辨識", model=self.model_size, audio_s=round(audio_s, 2)):
            segments, _ = self.whisper.transcribe(
                audio_np,
                language=self.language,
                beam_size=5,
            )
            segs = list(segments)
            text = "".join(seg.text for seg in segs).strip()
        # 辨識文字也進 log：對話視窗會被捲走，事後要對「收到幾秒音訊 → 辨識成什麼 → 她回什麼」只能靠 log。
        # 空字串也照印（repr 顯示成 ''）：分得出「沒聽到」與「聽到但辨識不出字」。
        logger.info(f"辨識了 {audio_s:.1f} 秒的音訊（{self.model_size}）：{text!r}")
        # 非語音閘門的樣本（待辦 P13）：只記錄、不攔截。Whisper 每段自報的「不是語音」機率與平均對數機率，
        # 累積幻覺句與真話的樣本後再定門檻與要不要攔（〈現況-語音〉第三節第 7 點：量測要雙向）。
        # ⚠️ 不改用 transcribe(vad_filter=True)：上面的 Silero 已判過一次，那會在 Whisper 裡再跑一次。
        for seg in segs:
            logger.info(f"  段 {seg.start:.1f}–{seg.end:.1f}s no_speech_prob={seg.no_speech_prob:.2f} "
                        f"avg_logprob={seg.avg_logprob:.2f}：{seg.text.strip()!r}")
        console.emit(f"📝 辨識結果：{text}")
        return text

    def close(self):
        """程式結束時呼叫：進行中的 listen() 在下一個音框（約 32 ms）內結束。"""
        self._stop.set()
