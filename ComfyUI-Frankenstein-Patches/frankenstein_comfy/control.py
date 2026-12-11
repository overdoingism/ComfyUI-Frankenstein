# SPDX-License-Identifier: GPL-3.0-only
#
# control.py - 本插件向 Frankenstein 控制面（ComfyUI-Frankenstein 的 /frankenstein/）註冊區段時用的兩個小工具
# 本檔由 Claude（AI）撰寫，2026-12-07。內容照 ComfyUI-Frankenstein 的 frankenstein_comfy/control.py
# 的 registry() 與 insert_model_nodes() 抄過來；控制面本身（設定、網頁、送出工作流時的處理）留在那個插件。
#
# 註冊介面（和 ComfyUI-Frankenstein 的 control.py 約定，ComfyUI-Frankenstein-GGUF 也一樣）：
# - 共用的登記處是 sys.modules["frankenstein_registry"]（誰先載入誰建立，只放資料），區段放在它的 SECTIONS（dict）。
#   插件的載入順序不影響：控制面在處理請求時才讀 SECTIONS。
# - 區段是一個 dict：title、order、plugin、fields（[{key, label, choices, default}]，可以是空的）、note、
#   on_prompt(prompt, settings, info) → 摘要 dict（可以就地改 prompt）、status() → dict（features、rows、其他欄位）。
# - 沒裝 ComfyUI-Frankenstein 時沒有人呼叫這些區段：補丁、節點與環境變數照常作用，只是沒有全域設定與網頁。
import sys
import types


def registry():
    """共用的登記處（sys.modules["frankenstein_registry"]）；還沒有就建立。"""
    reg = sys.modules.get("frankenstein_registry")
    if reg is None:
        reg = types.ModuleType("frankenstein_registry")
        reg.__doc__ = "Frankenstein control-plane registry: SECTIONS = {name: section dict} (data only)."
        reg.SECTIONS = {}
        sys.modules["frankenstein_registry"] = reg
    return reg


def _class_info(class_type):
    """(MODEL 型別的輸入名稱, 輸出裡有沒有 MODEL)；不認得的節點回 None。"""
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS.get(class_type)
    if cls is None:
        return None
    try:
        it = cls.INPUT_TYPES()
        names = [n for sec in ("required", "optional") for n, spec in (it.get(sec) or {}).items()
                 if isinstance(spec, (tuple, list)) and spec and spec[0] == "MODEL"]
        outs = cls.RETURN_TYPES
        return names, any(o == "MODEL" for o in (outs or ()))
    except Exception:
        return None


def insert_model_nodes(prompt, node_class, inputs, title, tag="global", class_info=None):
    """在 API 格式的 prompt（dict，就地修改）每個「吃 MODEL、不輸出 MODEL」的節點（KSampler、BasicGuider…）的 MODEL 輸入
    前面插一個 node_class（輸入＝inputs 加上 model 連線）；回傳插入的節點 id。
    - 同一個來源（節點 id, 輸出）只插一個，多個使用者（例如 BasicGuider 與 BasicScheduler）共用。
    - 工作流裡自己接了 node_class 的模型（以載入器為單位）不插：節點優先。路上已經有 node_class 的也不插。"""
    class_info = class_info or _class_info

    def is_link(v):
        return isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int)

    def upstream(src):
        """沿著 MODEL 型別的輸入往上走：(路上的節點, 根＝沒有 MODEL 輸入的節點，通常是載入器)。"""
        seen, roots, stack = set(), set(), [src]
        while stack:
            nid = stack.pop()
            if nid in seen or nid not in prompt:
                continue
            seen.add(nid)
            node = prompt[nid]
            info = class_info(node.get("class_type"))
            links = [node.get("inputs", {}).get(n) for n in (info[0] if info else ())]
            links = [v for v in links if is_link(v)]
            if not links:
                roots.add(nid)
            stack.extend(v[0] for v in links)
        return seen, roots

    covered = set()
    for nid, node in prompt.items():
        if isinstance(node, dict) and node.get("class_type") == node_class:
            covered |= upstream(nid)[1]

    def handled_by_node(src):
        nodes_on_path, roots = upstream(src)
        return any(prompt[n].get("class_type") == node_class for n in nodes_on_path) or bool(roots & covered)

    added = {}
    for nid in list(prompt):
        node = prompt[nid]
        if not isinstance(node, dict):
            continue
        info = class_info(node.get("class_type"))
        if info is None or info[1] or not info[0]:
            continue                                    # 不認得、或本身輸出 MODEL（中間的補丁節點）、或不吃 MODEL
        for name in info[0]:
            v = node.get("inputs", {}).get(name)
            if not is_link(v) or handled_by_node(v[0]):
                continue
            key = (v[0], v[1])
            new_id = added.get(key)
            if new_id is None:
                new_id = "franken_%s_%s_%d" % (tag, str(v[0]).replace(":", "_"), v[1])
                while new_id in prompt:
                    new_id += "_"
                node_inputs = dict(inputs)
                node_inputs["model"] = [v[0], v[1]]
                prompt[new_id] = {"class_type": node_class, "inputs": node_inputs, "_meta": {"title": title}}
                added[key] = new_id
            node["inputs"][name] = [new_id, 0]
    return list(added.values())
