# control.py - Frankenstein 的控制面：全域設定（frankenstein.json）、各插件註冊的區段、送出工作流時的處理、狀態
# 本檔由 Claude（AI）撰寫，2026-12-02（全域設定＋節點可以覆寫；網頁與 HTTP API 給人與 AI 代理共用一份設定；
# 控制面只有一個，留在本插件，ComfyUI-Frankenstein-GGUF 等插件向它註冊區段）。
#
# 區段（section）：
# - 共用的登記處是 sys.modules["frankenstein_registry"]（誰先載入誰建立，只放資料），區段放在它的 SECTIONS（dict，
#   名稱 → 區段）。插件的載入順序不影響：這裡在處理請求時才讀 SECTIONS。
# - 區段是一個 dict：
#     title、order（排序，小的在前）、plugin、note
#     fields：[{key, label, choices, default}]（可以是空的：只有狀態）
#     on_prompt(prompt, settings, info)：每個送出的工作流呼叫一次；可以就地改 prompt；回傳摘要 dict
#       （result：一句話；rows：[[標籤, 文字]] 顯示用；其他欄位照樣放進 last_queued）。info＝{prompt_id, extra_data}
#     status()：回傳 dict（features：{名稱: bool}；rows：[[標籤, 文字]] 顯示用；其他欄位照樣放進狀態 API）
# - 本插件自己的區段：prewarm（prewarm.py）。ComfyUI 本體的補丁（attention、wan_vace…）的區段由
#   ComfyUI-Frankenstein-Patches 註冊（2026-12-07 拆出）。
# - 區段在 on_prompt 裡把「接在模型上的節點」插到取樣類節點前面的工具（insert_model_nodes）在各插件自己的
#   control.py（2026-12-07 隨注意力搬到 ComfyUI-Frankenstein-Patches；ComfyUI-Frankenstein-GGUF 本來就有一份）。
#
# 設定：
# - 存在 ComfyUI 使用者目錄的 frankenstein.json：{區段: {key: value}}。檔案裡沒註冊的區段原樣保留（暫時沒裝的插件
#   的設定不會被洗掉）；值不在 choices 裡的用預設值（log 警告一次）。
# - HTTP API（web_api.py）、網頁（/frankenstein/）、ComfyUI 的側邊欄、AI 代理（curl）都經過同一份設定。
#
# 送出工作流（PromptServer 的 on_prompt 鉤子，不分網頁、comfy-mcp、腳本）：
# - 沒有 prompt_id 的補一個（狀態裡的記錄和取樣時的 prompt_id 對得起來）。
# - extra_data 帶 {"frankenstein": {"global": false}} 的不交給任何區段（量測腳本用；這個標記是本插件自己定的）。
# - 依 order 把 prompt 交給各區段的 on_prompt；某個區段出錯時，它對 prompt 的修改還原、log 例外，其他區段照常。
import copy
import datetime
import json
import logging
import os
import sys
import threading
import types
import uuid

SETTINGS_FILE = "frankenstein.json"
OPT_OUT_KEY = "frankenstein"            # extra_data.frankenstein.global = false：這次不套用全域設定

_LOCK = threading.Lock()
_RAW = {}                        # 檔案裡的設定（含沒註冊的區段）
_PATH = None                     # None＝還沒載入（第一次讀設定時載入）
_LAST_QUEUED = None
_WARNED = set()
_INSTALLED = False


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def registry():
    """共用的登記處（sys.modules["frankenstein_registry"]）；還沒有就建立。"""
    reg = sys.modules.get("frankenstein_registry")
    if reg is None:
        reg = types.ModuleType("frankenstein_registry")
        reg.__doc__ = "Frankenstein control-plane registry: SECTIONS = {name: section dict} (data only)."
        reg.SECTIONS = {}
        sys.modules["frankenstein_registry"] = reg
    return reg


def sections():
    """{名稱: 區段}，依 (order, 名稱) 排序。"""
    items = [(n, s) for n, s in list(registry().SECTIONS.items()) if isinstance(s, dict)]
    return dict(sorted(items, key=lambda x: (x[1].get("order", 100), x[0])))


def _fields():
    """{區段: {key: field}}：有設定欄位的區段。"""
    out = {}
    for name, sec in sections().items():
        fs = {f["key"]: f for f in (sec.get("fields") or []) if isinstance(f, dict) and "key" in f}
        if fs:
            out[name] = fs
    return out


def choices():
    return {name: {k: list(f.get("choices") or []) for k, f in fs.items()} for name, fs in _fields().items()}


def defaults():
    return {name: {k: f.get("default") for k, f in fs.items()} for name, fs in _fields().items()}


def settings_path():
    import folder_paths
    return os.path.join(folder_paths.get_user_directory(), SETTINGS_FILE)


# ---------------------------------------------------------------- 設定

def _effective(raw):
    """檔案裡的設定 → 已註冊區段的有效設定（缺的、不合法的用預設值）。"""
    out = {}
    for name, fs in _fields().items():
        vals = raw.get(name) if isinstance(raw.get(name), dict) else {}
        sec = {}
        for k, f in fs.items():
            v = vals.get(k, f.get("default"))
            if v not in (f.get("choices") or []):
                key = (name, k, repr(v))
                if key not in _WARNED:
                    _WARNED.add(key)
                    logging.warning("[Frankenstein] settings: %s.%s = %r is not one of %s; using %r",
                                    name, k, v, f.get("choices"), f.get("default"))
                v = f.get("default")
            sec[k] = v
        out[name] = sec
    return out


def validate(patch):
    """檢查 patch（部分設定，例如 {"quant_linear": {"format": "fp8"}}），回傳錯誤訊息清單。"""
    fields = _fields()
    if not isinstance(patch, dict):
        return ["settings must be a JSON object, e.g. {\"<section>\": {\"<key>\": \"<value>\"}}"]
    errors = []
    for sec, values in patch.items():
        if sec not in fields:
            errors.append("unknown section %r (known: %s)" % (sec, ", ".join(fields) or "none"))
            continue
        if not isinstance(values, dict):
            errors.append("%s must be an object" % sec)
            continue
        for key, value in values.items():
            f = fields[sec].get(key)
            if f is None:
                errors.append("unknown key %s.%s (known: %s)" % (sec, key, ", ".join(fields[sec])))
            elif value not in (f.get("choices") or []):
                errors.append("%s.%s must be one of %s, got %r" % (sec, key, list(f.get("choices") or []), value))
    return errors


def load(path=None):
    """從檔案載入設定；檔案不在＝預設，壞掉＝預設（log 警告）。回傳有效設定。"""
    global _RAW, _PATH
    path = path or settings_path()
    raw = {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            raw = data
        else:
            logging.warning("[Frankenstein] %s is not a JSON object; using defaults", path)
    except FileNotFoundError:
        pass
    except Exception:
        logging.warning("[Frankenstein] cannot read %s; using defaults", path)
    with _LOCK:
        _RAW, _PATH = raw, path
        _WARNED.clear()
    return get_settings()


def get_settings():
    if _PATH is None:
        load()
    with _LOCK:
        raw = copy.deepcopy(_RAW)
    return _effective(raw)


def update_settings(patch):
    """檢查、合併並寫檔（先寫暫存檔再改名）。回傳 (有效設定, 錯誤訊息清單)；有錯誤時不改。"""
    if _PATH is None:
        load()
    errors = validate(patch)
    if errors:
        return get_settings(), errors
    with _LOCK:
        before = _effective(_RAW)
        raw = copy.deepcopy(_RAW)
        for sec, values in patch.items():
            cur = raw.get(sec) if isinstance(raw.get(sec), dict) else {}
            cur.update(values)
            raw[sec] = cur
        tmp = _PATH + ".tmp"
        os.makedirs(os.path.dirname(_PATH) or ".", exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2)
        os.replace(tmp, _PATH)
        _RAW.clear()
        _RAW.update(raw)
        new = _effective(raw)
    for sec in patch:
        if new.get(sec) != before.get(sec):
            logging.info("[Frankenstein] settings: %s = %s", sec, json.dumps(new.get(sec)))
    return new, []


# ---------------------------------------------------------------- 送出工作流

def on_prompt(json_data):
    global _LAST_QUEUED
    try:
        prompt = json_data.get("prompt")
        if not isinstance(prompt, dict):
            return json_data
        if json_data.get("prompt_id") is None:
            json_data["prompt_id"] = str(uuid.uuid4())       # 記在狀態裡，和取樣時的 prompt_id 對得起來
        extra = json_data.get("extra_data") or {}
        rec = {"time": _now(), "prompt_id": json_data["prompt_id"],
               "source": extra.get("comfy_usage_source"),          # 只顯示用，不影響處理
               "opted_out": False, "sections": {}}
        opt = extra.get(OPT_OUT_KEY)
        if isinstance(opt, dict) and opt.get("global") is False:
            rec["opted_out"] = True
            rec["result"] = "skipped: the request opted out (extra_data.frankenstein.global = false)"
        else:
            settings = get_settings()
            info = {"prompt_id": json_data["prompt_id"], "extra_data": extra}
            for name, sec in sections().items():
                fn = sec.get("on_prompt")
                if not callable(fn):
                    continue
                backup = copy.deepcopy(prompt)
                try:
                    summary = fn(prompt, copy.deepcopy(settings.get(name, {})), info)
                except Exception:
                    logging.exception("[Frankenstein] section %s: on_prompt failed; its changes to the workflow were undone",
                                      name)
                    prompt.clear()
                    prompt.update(backup)
                    summary = {"result": "error (see the ComfyUI log); the workflow was left unchanged by this section"}
                rec["sections"][name] = summary if isinstance(summary, dict) else {"result": str(summary)}
            if not rec["sections"]:
                rec["result"] = "no registered section handles workflows"
        _LAST_QUEUED = rec
    except Exception:
        logging.exception("[Frankenstein] on_prompt failed; prompt left as it was")
    return json_data


# ---------------------------------------------------------------- 狀態

def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except Exception:
        return repr(v)


def status():
    out_secs, features = {}, {}
    for name, sec in sections().items():
        st = {}
        fn = sec.get("status")
        if callable(fn):
            try:
                st = fn() or {}
            except Exception:
                logging.exception("[Frankenstein] section %s: status failed", name)
                st = {"rows": [["error", "status failed (see the ComfyUI log)"]]}
        features.update(st.get("features") or {})
        out_secs[name] = {
            "title": sec.get("title", name), "plugin": sec.get("plugin"), "note": sec.get("note"),
            "fields": [{k: f.get(k) for k in ("key", "label", "choices", "default")} for f in (sec.get("fields") or [])],
            "status": _jsonable(st),
        }
    return {
        "settings": get_settings(),
        "choices": choices(),
        "sections": out_secs,
        "features": features,
        "last_queued": _jsonable(copy.deepcopy(_LAST_QUEUED)),
    }


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from server import PromptServer
        load()
        PromptServer.instance.add_on_prompt_handler(on_prompt)
    except Exception:
        logging.exception("[Frankenstein] cannot register the control plane (global settings)")
        return False
    _INSTALLED = True
    return True
