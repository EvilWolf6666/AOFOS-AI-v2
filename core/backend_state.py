# core/backend_state.py
"""
推理後端（llama-server）狀態的讀取與比對：只有判斷，沒有輸出。

對外：
  root_url(base_url)        "http://h:p/v1" → "http://h:p"
  get_json(url, timeout)    GET 並解析 JSON；失敗直接丟例外
  same_path(a, b)           兩個檔案路徑是否指同一處（大小寫、斜線不計）
  fetch_state(root)         一次取回 /props、/v1/models、/lora-adapters
  lora_mismatch(loras, want)   掛的 LoRA 與 config 不符時回說明，相符回 None
  config_mismatches(state, …)  模型檔、alias、LoRA 三項比對，回不符清單

用的人：core/backend_check（啟動時記 log、不中斷）、tools/eval_runner（不符就不跑）、
tools/chat_probe（只確認連得上）。比對規則只寫在這裡，三處不再各寫一份。

本檔只用標準庫，刻意不 import config 與 core.logger：
工具的主行程（eval_runner）import 它時不會建 logger、不會寫每日 log；值一律由呼叫端傳入。
"""

from __future__ import annotations

import json
import os
import urllib.request


def root_url(base_url: str) -> str:
    root = base_url.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def same_path(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def fetch_state(root: str, timeout: float = 10.0) -> dict:
    """回 {"props", "models"（id 清單）, "loras"}。任一端點失敗就丟例外，由呼叫端決定怎麼報。"""
    props = get_json(f"{root}/props", timeout)
    models = [m.get("id") for m in get_json(f"{root}/v1/models", timeout).get("data", [])]
    loras = get_json(f"{root}/lora-adapters", timeout)
    return {"props": props, "models": models, "loras": loras}


def lora_mismatch(loras: list, want: str | None) -> str | None:
    """want＝config 的 --lora（None＝不掛）。要求：恰好一個作用中、路徑相同、scale 1；不掛時不得有作用中的。"""
    active = [x for x in loras if float(x.get("scale", 0)) != 0]
    if want:
        if len(active) != 1 or not same_path(active[0].get("path"), want) or float(active[0]["scale"]) != 1:
            return f"LoRA 不符：config 要 {want}（scale 1），後端是 {loras}"
    elif active:
        return f"config 沒有 --lora，但後端掛著作用中的 LoRA：{active}"
    return None


def config_mismatches(state: dict, *, model_path: str | None, alias: str | None,
                      lora: str | None) -> list[str]:
    props, models = state["props"], state["models"]
    bad: list[str] = []
    if not same_path(props.get("model_path"), model_path):
        bad.append(f"後端載入的模型檔 {props.get('model_path')} ≠ config 的 {model_path}")
    if alias not in models:
        bad.append(f"後端的 model id {models} 不含 config 的 alias「{alias}」（改了 config 沒重開後端？）")
    msg = lora_mismatch(state["loras"], lora)
    if msg:
        bad.append(msg)
    return bad
