# web_api.py - ComfyUI 伺服器上的 /frankenstein/：給人用的網頁，和給 AI 代理（curl 等）用的 HTTP API，背後是同一份設定
# 本檔由 Claude（AI）撰寫，2026-12-02（像 llama.cpp 的 server 那樣，ComfyUI 上也提供一個網頁；人和 AI 代理用同一份設定）。
#
# 和 ComfyUI 同一個埠（例如 http://127.0.0.1:8188）：
#   GET  /frankenstein/                網頁（設定＋狀態）
#   GET  /frankenstein/api/settings    {"settings": {區段: {...}}, "choices": {區段: {...}}}（已註冊的區段）
#   POST /frankenstein/api/settings    部分設定，例如 {"quant_linear": {"format": "fp8", "attention": "keep q,k"}}；
#                                      值不合法時 400，設定不變
#   GET  /frankenstein/api/status      設定、各區段（標題、欄位、狀態）、載入的功能、最近一次送出的工作流怎麼處理
# ComfyUI 會把自訂的路由也掛一份在 /api 底下（/api/frankenstein/...）。和 ComfyUI 自己的 API 一樣沒有登入。
import os

from aiohttp import web

from . import control

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")
_INSTALLED = False


def _settings_body(settings, error=None):
    body = {"settings": settings, "choices": control.choices()}
    if error:
        body["error"] = error
    return body


def add_routes(routes):
    @routes.get("/frankenstein")
    async def frankenstein_redirect(request):
        raise web.HTTPFound("/frankenstein/")

    @routes.get("/frankenstein/")
    async def frankenstein_page(request):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-cache"})

    @routes.get("/frankenstein/api/settings")
    async def frankenstein_get_settings(request):
        return web.json_response(_settings_body(control.get_settings()))

    @routes.post("/frankenstein/api/settings")
    async def frankenstein_post_settings(request):
        try:
            patch = await request.json()
        except Exception:
            return web.json_response(_settings_body(control.get_settings(), "request body must be JSON"), status=400)
        settings, errors = control.update_settings(patch)
        if errors:
            return web.json_response(_settings_body(settings, "; ".join(errors)), status=400)
        return web.json_response(_settings_body(settings))

    @routes.get("/frankenstein/api/status")
    async def frankenstein_status(request):
        return web.json_response(control.status())


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    from server import PromptServer
    add_routes(PromptServer.instance.routes)
    _INSTALLED = True
    return True
