import json
import os
import urllib.request
import urllib.error

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
TEMPLATE_PATH = os.path.join(BASE_DIR, "差旅费报销明细表(2026模版) .xls")

DEFAULT_SETTINGS = {
    "provider": "volcengine",  # volcengine | openai_compatible | local_only
    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
    "api_key": "",
    "model": "doubao-seed-1-6-251015",
    "claimant_name": "",
    "taxi_category": "city_transport",  # city_transport (市内交通) | bus (汽车)
    "daily_meal": 0.0,
    "daily_stipend": 0.0,
    "default_year": 2026,
}


def load_settings() -> dict:
    data = dict(DEFAULT_SETTINGS)
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                data.update(saved)
        except Exception:
            pass
    return data


def save_settings(updates: dict) -> dict:
    current = load_settings()
    for k in DEFAULT_SETTINGS:
        if k in updates and updates[k] is not None:
            current[k] = updates[k]
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(current, f, ensure_ascii=False, indent=2)
    return current


def test_llm_connection(settings: dict = None) -> dict:
    cfg = settings or load_settings()
    provider = cfg.get("provider", "volcengine")
    if provider == "local_only":
        return {"ok": True, "mode": "local_only", "message": "当前为纯本地离线智能引擎模式（PyMuPDF + RapidOCR）"}

    api_key = (cfg.get("api_key") or "").strip()
    base_url = (cfg.get("base_url") or "https://ark.cn-beijing.volces.com/api/v3").strip().rstrip("/")
    model = (cfg.get("model") or "").strip()

    if not api_key:
        return {
            "ok": False,
            "mode": "local_fallback",
            "message": "尚未配置 API Key，当前自动使用本地离线智能引擎。配置有效 Key 后即可启用多模态大模型识图与对话。",
        }

    url = f"{base_url}/chat/completions"
    payload = {
        "model": model or "doubao-seed-1-6-251015",
        "messages": [{"role": "user", "content": "请仅回复OK"}],
        "max_tokens": 10,
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            reply = body.get("choices", [{}])[0].get("message", {}).get("content", "")
            return {
                "ok": True,
                "mode": "llm_agent",
                "message": f"大模型连接成功（模型: {model}，响应: {reply.strip()[:20]}）",
            }
    except urllib.error.HTTPError as e:
        err_text = e.read().decode("utf-8", errors="replace")
        hint = err_text
        if "API key format is incorrect" in err_text:
            hint = (
                "火山方舟 API Key 格式不正确：豆包（火山方舟 Ark）要求 36 位带横杠的 UUID 格式 Key "
                "（形如 xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx，在【火山方舟控制台 -> API Key 管理】中获取）。"
                "你填入的 32 位字符串可能是火山引擎访问控制的 SK 或第三方中转站 Key。当前已自动切换为【本地智能解析引擎】兜底。"
            )
        elif "ModelNotOpen" in err_text or "InvalidEndpointOrModel" in err_text or e.code == 404:
            hint = (
                f"API Key 验证通过，但模型或推理接入点「{model}」未开通或不存在。"
                "请在火山方舟控制台【开通管理】开通对应豆包视觉模型，或填入你的推理接入点 ID（形如 ep-2026xxxx-xxxxx）。"
            )
        return {"ok": False, "mode": "local_fallback", "message": hint, "raw_error": err_text[:300]}
    except Exception as e:
        return {"ok": False, "mode": "local_fallback", "message": f"连接失败: {e}（已自动启用本地离线引擎兜底）"}
