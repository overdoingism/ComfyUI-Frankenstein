// frankenstein.js - ComfyUI 側邊欄的 Frankenstein 面板：各插件註冊的全域設定
// 本檔由 Claude（AI）撰寫，2026-12-02（全域設定＋節點可以覆寫；面板只有一個，內容依各插件註冊的區段產生）。
// 讀寫的是本插件的 HTTP API（/frankenstein/api/status、/frankenstein/api/settings，frankenstein_comfy/web_api.py），
// 和獨立網頁 /frankenstein/、AI 代理用的是同一份設定。後端在每個工作流送出時套用（frankenstein_comfy/control.py）。
import { app } from "../../../scripts/app.js";        // 本檔在 /extensions/<套件>/js/ 底下

const BASE = "frankenstein/api/";                       // 相對於 ComfyUI 的根網址

async function call(path, patch) {
    const r = await fetch(BASE + path, patch ? {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
    } : undefined);
    const body = await r.json();
    return { ok: r.ok, body };
}

function makeRow(root, label, values, value, onChange) {
    const row = document.createElement("label");
    row.style.cssText = "display:flex;flex-direction:column;gap:4px;margin:0 0 12px 0;font-size:13px;";
    const text = document.createElement("span");
    text.textContent = label;
    const sel = document.createElement("select");
    sel.style.cssText = "padding:4px 6px;background:var(--comfy-input-bg);color:var(--input-text);" +
        "border:1px solid var(--border-color);border-radius:4px;";
    for (const v of values) sel.add(new Option(v, v));
    sel.value = value;
    sel.addEventListener("change", () => onChange(sel.value));
    row.append(text, sel);
    root.appendChild(row);
    return sel;
}

async function render(el) {
    el.innerHTML = "";
    const root = document.createElement("div");
    root.style.cssText = "padding:12px;color:var(--fg-color);";
    el.appendChild(root);
    let r;
    try {
        r = await call("status");
    } catch (e) {
        root.textContent = "Cannot read settings: " + e;
        return;
    }
    const sels = {};
    let any = false;
    for (const [name, sec] of Object.entries(r.body.sections || {})) {
        if (!sec.fields || !sec.fields.length) continue;
        any = true;
        const h = document.createElement("div");
        h.textContent = sec.title;
        h.style.cssText = "font-weight:600;margin:0 0 12px 0;";
        root.appendChild(h);
        const msg = document.createElement("div");
        msg.style.cssText = "font-size:12px;min-height:1.5em;margin-bottom:8px;";
        const cur = r.body.settings[name] || {};
        for (const f of sec.fields) {
            const id = name + "/" + f.key;
            sels[id] = makeRow(root, f.label || f.key, f.choices, cur[f.key] ?? f.default, async (v) => {
                const res = await call("settings", { [name]: { [f.key]: v } });
                for (const [k, s] of Object.entries(sels)) {
                    const [n, key] = k.split("/");
                    const val = res.body.settings[n] && res.body.settings[n][key];
                    if (val !== undefined) s.value = val;
                }
                msg.textContent = res.ok ? "Saved." : res.body.error;
            });
        }
        root.appendChild(msg);
        if (sec.note) {
            const note = document.createElement("div");
            note.style.cssText = "font-size:12px;opacity:0.75;line-height:1.5;margin-bottom:16px;";
            note.textContent = sec.note;
            root.appendChild(note);
        }
    }
    if (!any) {
        const none = document.createElement("div");
        none.style.cssText = "font-size:12px;opacity:0.75;";
        none.textContent = "No plugin has registered settings.";
        root.appendChild(none);
    }
    const link = document.createElement("a");
    link.href = "frankenstein/";
    link.target = "_blank";
    link.textContent = "Open the Frankenstein page (status, API) ↗";
    link.style.cssText = "display:inline-block;margin-top:12px;font-size:12px;color:var(--p-primary-color, #4ea1ff);";
    root.appendChild(link);
}

app.registerExtension({
    name: "Frankenstein.Panel",
    async setup() {
        const em = app.extensionManager;
        if (!em || typeof em.registerSidebarTab !== "function") return;
        em.registerSidebarTab({
            id: "frankenstein",
            icon: "pi pi-bolt",
            title: "Frankenstein",
            tooltip: "Frankenstein: global settings",
            type: "custom",
            render: (el) => { render(el); },
        });
    },
});
