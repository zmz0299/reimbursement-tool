import json
import os
import re
import urllib.request
import uuid
from typing import Dict, Any, List, Tuple

from .config import load_settings, save_settings, test_llm_connection, BASE_DIR
from .parser_engine import (
    CATEGORY_LABELS,
    unpack_uploaded_files,
    parse_single_file,
    parse_any_date,
    parse_filename_hints,
    reconcile_and_deduplicate,
)
from .excel_exporter import build_table_preview

STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace_state.json")


def _default_state() -> Dict[str, Any]:
    cfg = load_settings()
    return {
        "expenses": [],
        "audit_logs": [],
        "meta": {
            "claimant_name": cfg.get("claimant_name") or "",
            "taxi_category": cfg.get("taxi_category") or "city_transport",
            "daily_meal": float(cfg.get("daily_meal") or 0.0),
            "daily_stipend": float(cfg.get("daily_stipend") or 0.0),
            "cash_advances": [],
        },
        "messages": [
            {
                "role": "assistant",
                "content": (
                    "你好！我是你的 **差旅报销智能体 (Reimburse Agent)**。\n\n"
                    "你可以直接：\n"
                    "1. **拖拽上传图片、PDF发票、滴滴行程单或 ZIP 压缩包**（也可以点下方按钮一键导入 `6.29-7.2` 票据测试）；\n"
                    "2. **直接用自然语言对我说**：例如 *“报销人填李明”*、*“每天加 50 元餐补”*、*“6月28日借支了 2000 元”*、*“加上一笔 7月2日 高铁票 武汉-珠海 463 元”*、*“把出租车放到汽车那一列”*；\n"
                    "3. 在右侧实时核对 2026 报销明细表，一键导出带公式与原版样式的 `.xls` 文件！"
                ),
            }
        ],
    }


class ReimburseAgent:
    def __init__(self):
        self.state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "expenses" in data and "meta" in data:
                    return data
            except Exception:
                pass
        return _default_state()

    def save_state(self):
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)

    def reset_workspace(self) -> Dict[str, Any]:
        self.state = _default_state()
        self.save_state()
        return self.get_full_payload()

    def get_full_payload(self) -> Dict[str, Any]:
        cfg = load_settings()
        preview = build_table_preview(self.state["expenses"], self.state["meta"])
        return {
            "expenses": self.state["expenses"],
            "audit_logs": self.state["audit_logs"],
            "meta": self.state["meta"],
            "messages": self.state["messages"][-40:],
            "preview": preview,
            "settings": {
                "provider": cfg.get("provider"),
                "base_url": cfg.get("base_url"),
                "api_key_masked": self._mask_key(cfg.get("api_key", "")),
                "has_api_key": bool((cfg.get("api_key") or "").strip()),
                "model": cfg.get("model"),
                "default_year": cfg.get("default_year", 2026),
            },
        }

    @staticmethod
    def _mask_key(key: str) -> str:
        k = (key or "").strip()
        if len(k) <= 8:
            return "*" * len(k)
        return f"{k[:4]}...{k[-4:]}"

    def ingest_files(self, file_paths: List[str], extract_dir: str) -> Tuple[int, List[str]]:
        cfg = load_settings()
        conn = test_llm_connection(cfg)
        use_llm = bool(conn.get("ok") and conn.get("mode") == "llm_agent")

        unpacked = unpack_uploaded_files(file_paths, extract_dir)
        new_raw_items: List[Dict[str, Any]] = []
        step_logs: List[str] = []

        for fp, disp_name in unpacked:
            items, logs = parse_single_file(fp, disp_name, cfg, use_llm_vision=use_llm)
            new_raw_items.extend(items)
            step_logs.extend(logs)

        before_cnt = len(self.state["expenses"])
        merged, dedup_logs = reconcile_and_deduplicate(self.state["expenses"], new_raw_items)
        all_new_logs = step_logs + dedup_logs

        self.state["expenses"] = merged
        for lg in all_new_logs:
            if lg not in self.state["audit_logs"]:
                self.state["audit_logs"].append(lg)
        self.save_state()
        added_cnt = len(merged) - before_cnt
        return added_cnt, all_new_logs

    def update_single_expense(self, item_id: str, patch: Dict[str, Any]) -> bool:
        for it in self.state["expenses"]:
            if it["id"] == item_id:
                for k in ("date", "category", "route", "note"):
                    if k in patch and patch[k] is not None:
                        it[k] = str(patch[k]).strip()
                if "amount" in patch and patch["amount"] is not None:
                    it["amount"] = round(float(patch["amount"]), 2)
                if "count" in patch:
                    val = patch["count"]
                    it["count"] = int(val) if val not in (None, "", 0, "0") else None
                self.save_state()
                return True
        return False

    def add_manual_expense(self, data: Dict[str, Any]) -> Dict[str, Any]:
        cfg = load_settings()
        d = parse_any_date(str(data.get("date") or ""), int(cfg.get("default_year") or 2026)) or str(data.get("date") or "")
        item = {
            "id": uuid.uuid4().hex[:8],
            "doc_role": "expense",
            "date": d,
            "category": data.get("category") or "other",
            "amount": round(float(data.get("amount") or 0), 2),
            "route": str(data.get("route") or "").strip(),
            "count": int(data["count"]) if data.get("count") not in (None, "", 0, "0") else None,
            "note": str(data.get("note") or "").strip(),
            "source_file": data.get("source_file") or "手动/对话录入",
        }
        self.state["expenses"].append(item)
        self.state["expenses"], _ = reconcile_and_deduplicate([], self.state["expenses"])
        self.save_state()
        return item

    def delete_expense(self, item_id: str) -> bool:
        before = len(self.state["expenses"])
        self.state["expenses"] = [x for x in self.state["expenses"] if x["id"] != item_id]
        if len(self.state["expenses"]) != before:
            self.save_state()
            return True
        return False

    def update_meta(self, patch: Dict[str, Any]):
        meta = self.state["meta"]
        if "claimant_name" in patch and patch["claimant_name"] is not None:
            meta["claimant_name"] = str(patch["claimant_name"]).strip()
            save_settings({"claimant_name": meta["claimant_name"]})
        if "taxi_category" in patch and patch["taxi_category"] in ("city_transport", "bus", "rename_bus_to_taxi"):
            meta["taxi_category"] = patch["taxi_category"]
            save_settings({"taxi_category": meta["taxi_category"]})
        if "daily_meal" in patch and patch["daily_meal"] is not None:
            meta["daily_meal"] = round(float(patch["daily_meal"]), 2)
            save_settings({"daily_meal": meta["daily_meal"]})
        if "daily_stipend" in patch and patch["daily_stipend"] is not None:
            meta["daily_stipend"] = round(float(patch["daily_stipend"]), 2)
            save_settings({"daily_stipend": meta["daily_stipend"]})
        if "cash_advances" in patch and isinstance(patch["cash_advances"], list):
            meta["cash_advances"] = [str(x).strip() for x in patch["cash_advances"] if str(x).strip()]
        self.save_state()

    def handle_chat_turn(self, user_text: str, uploaded_paths: List[str] = None, extract_dir: str = "") -> Dict[str, Any]:
        user_text = (user_text or "").strip()
        uploaded_paths = uploaded_paths or []

        if user_text or uploaded_paths:
            file_badge = f"（附带 {len(uploaded_paths)} 个文件）" if uploaded_paths else ""
            display_msg = f"{user_text} {file_badge}".strip()
            self.state["messages"].append({"role": "user", "content": display_msg})

        added_cnt = 0
        new_logs: List[str] = []
        if uploaded_paths:
            added_cnt, new_logs = self.ingest_files(uploaded_paths, extract_dir)

        cfg = load_settings()
        conn = test_llm_connection(cfg)
        reply_parts: List[str] = []

        if uploaded_paths:
            preview = build_table_preview(self.state["expenses"], self.state["meta"])
            total_amt = preview["totals"]["row_total"]
            days_cnt = len(preview["rows"])
            reply_parts.append(
                f"已为你解析完上传的 **{len(uploaded_paths)}** 份文件，新增有效明细 **{added_cnt}** 条！"
                f"当前共覆盖 **{days_cnt}** 天，报销总计 **¥{total_amt:.2f}**。"
            )
            if new_logs:
                bullet_logs = "\n".join(f"- {lg}" for lg in new_logs[:8])
                reply_parts.append(f"**智能审计与去重记录：**\n{bullet_logs}")

        if user_text:
            if conn.get("ok") and conn.get("mode") == "llm_agent":
                llm_reply = self._run_llm_agent_command(user_text, cfg)
                reply_parts.append(llm_reply)
            else:
                local_reply = self._run_local_intent_agent(user_text, cfg)
                reply_parts.append(local_reply)

        if uploaded_paths and not self.state["meta"].get("claimant_name"):
            reply_parts.append(
                "💡 **温馨提示**：右上角「报销人」暂未填写，你可以直接对我说 *“报销人填某某”*，或者告诉我是否有 *每日餐补 / 津贴 / 借支明细* 需要一并填入。"
            )

        final_reply = "\n\n".join(p for p in reply_parts if p).strip() or "已就绪，请上传票据或输入指令。"
        self.state["messages"].append({"role": "assistant", "content": final_reply})
        self.save_state()
        return self.get_full_payload()

    def _run_llm_agent_command(self, user_text: str, cfg: Dict[str, Any]) -> str:
        """Uses LLM structured action planner to execute natural language table edits & Q&A."""
        api_key = cfg["api_key"].strip()
        base_url = cfg["base_url"].strip().rstrip("/")
        model = cfg["model"].strip()
        default_year = int(cfg.get("default_year") or 2026)

        system_prompt = f"""你是差旅报销智能体(Reimburse Agent)，负责帮用户管理并填写《差旅费报销明细表(2026模版)》。
默认年份: {default_year}
当前元数据: {json.dumps(self.state['meta'], ensure_ascii=False)}
当前消费明细列表: {json.dumps(self.state['expenses'], ensure_ascii=False)}
最近审计去重日志: {json.dumps(self.state['audit_logs'][-10:], ensure_ascii=False)}

你可以对报销表执行以下动作(actions数组)，并给用户简洁友好的中文回复(reply):
1. {{"action": "set_meta", "claimant_name": "...", "taxi_category": "city_transport|bus|rename_bus_to_taxi", "daily_meal": 50, "daily_stipend": 80}} (仅包含需要修改的字段)
2. {{"action": "add_advance", "text": "2026.6.25借2000元"}} 或 {{"action": "clear_advances"}}
3. {{"action": "add_expense", "date": "2026.7.2", "category": "flight|train|bus|didi|taxi|city_transport|hotel|meal|stipend|hospitality|other", "amount": 463.0, "route": "武汉-珠海", "count": 1, "note": ""}}
4. {{"action": "update_expense", "id": "明细id", "date": "...", "category": "...", "amount": 123.0, "route": "...", "note": "..."}}
5. {{"action": "delete_expense", "id": "明细id"}}
6. {{"action": "clear_all"}}

请严格只输出JSON对象（不要代码块）:
{{"actions": [...], "reply": "你的回复内容"}}"""

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.1,
        }
        try:
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                raw = body["choices"][0]["message"]["content"].strip()
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
                m = re.search(r"\{.*\}", raw, flags=re.S)
                plan = json.loads(m.group(0) if m else raw)
                self._execute_actions(plan.get("actions") or [])
                return plan.get("reply") or "已按你的要求更新报销表。"
        except Exception:
            return self._run_local_intent_agent(user_text, cfg)

    def _execute_actions(self, actions: List[Dict[str, Any]]):
        for act in actions:
            kind = act.get("action")
            if kind == "set_meta":
                self.update_meta(act)
            elif kind == "add_advance":
                txt = str(act.get("text") or "").strip()
                if txt:
                    advs = list(self.state["meta"].get("cash_advances") or [])
                    advs.append(txt)
                    self.update_meta({"cash_advances": advs})
            elif kind == "clear_advances":
                self.update_meta({"cash_advances": []})
            elif kind == "add_expense":
                self.add_manual_expense(act)
            elif kind == "update_expense" and act.get("id"):
                self.update_single_expense(act["id"], act)
            elif kind == "delete_expense" and act.get("id"):
                self.delete_expense(act["id"])
            elif kind == "clear_all":
                self.state["expenses"] = []
                self.state["audit_logs"] = []
                self.save_state()

    def _run_local_intent_agent(self, text: str, cfg: Dict[str, Any]) -> str:
        """Offline natural-language command parser so Agent chat works seamlessly even without API key."""
        default_year = int(cfg.get("default_year") or 2026)
        executed: List[str] = []

        # 1. Clear / Reset
        if any(k in text for k in ["清空全部", "全部清空", "重新开始", "重置表格"]):
            self.state["expenses"] = []
            self.state["audit_logs"] = []
            self.save_state()
            return "已清空所有消费明细和审计日志，可以重新上传新一批票据。"

        # 2. Claimant name: e.g. "报销人填朱亚平", "报销人：张三", "名字改成李四"
        m_name = re.search(r"(?:报销人|姓名|名字)\s*(?:填|设为|改成|改为|是|:|：)\s*([\u4e00-\u9fa5A-Za-z]{2,10})", text)
        if m_name:
            name = m_name.group(1)
            self.update_meta({"claimant_name": name})
            executed.append(f"已将报销人设为 **{name}**")

        # 3. Taxi column mapping
        if "出租" in text and any(k in text for k in ["列", "栏", "放", "归", "改"]):
            if "改" in text and ("汽车列" in text or "改成出租" in text):
                self.update_meta({"taxi_category": "rename_bus_to_taxi"})
                executed.append("已将表格第 I 列标题由「汽车」改为「**出租车**」，并将出租车费用归入该列")
            elif "汽车" in text:
                self.update_meta({"taxi_category": "bus"})
                executed.append("已将出租车费用归入「**汽车**」列")
            elif "市内交通" in text:
                self.update_meta({"taxi_category": "city_transport"})
                executed.append("已将出租车费用归入「**市内交通**」列")

        # 4. Daily meal / stipend allowance
        m_meal = re.search(r"(?:每天|每日)?餐补\s*(?:设为|改成|加|填|:|：)?\s*(\d+(?:\.\d{1,2})?)", text)
        if "取消餐补" in text or "餐补清零" in text:
            self.update_meta({"daily_meal": 0})
            executed.append("已取消每日自动餐补")
        elif m_meal and not parse_any_date(text, default_year):
            val = float(m_meal.group(1))
            self.update_meta({"daily_meal": val})
            executed.append(f"已设置每日餐补为 **¥{val:.2f}**")

        m_stip = re.search(r"(?:每天|每日)?津贴\s*(?:设为|改成|加|填|:|：)?\s*(\d+(?:\.\d{1,2})?)", text)
        if "取消津贴" in text or "津贴清零" in text:
            self.update_meta({"daily_stipend": 0})
            executed.append("已取消每日自动津贴")
        elif m_stip and not parse_any_date(text, default_year):
            val = float(m_stip.group(1))
            self.update_meta({"daily_stipend": val})
            executed.append(f"已设置每日津贴为 **¥{val:.2f}**")

        # 5. Cash advance (借支明细)
        if "清空借支" in text or "删除借支" in text:
            self.update_meta({"cash_advances": []})
            executed.append("已清空本次报销借支明细")
        elif "借" in text and re.search(r"\d+", text):
            d_adv = parse_any_date(text, default_year)
            m_adv_amt = re.search(r"借[支了款]?\s*(\d+(?:\.\d{1,2})?)\s*元?", text)
            if m_adv_amt:
                amt_s = m_adv_amt.group(1)
                line_s = f"{d_adv}借{amt_s}元" if d_adv else f"借支{amt_s}元"
                advs = list(self.state["meta"].get("cash_advances") or [])
                advs.append(line_s)
                self.update_meta({"cash_advances": advs})
                executed.append(f"已添加借支明细：**{line_s}**")

        # 6. Delete an expense by date / amount
        if any(k in text for k in ["删掉", "删除", "去掉"]) and "借支" not in text:
            d_del = parse_any_date(text, default_year)
            m_amt = re.search(r"(\d+(?:\.\d{1,2})?)\s*元", text)
            target_amt = float(m_amt.group(1)) if m_amt else None
            removed = []
            kept = []
            for it in self.state["expenses"]:
                match_d = (not d_del or it.get("date") == d_del)
                match_a = (target_amt is None or abs(it["amount"] - target_amt) < 0.01)
                if match_d and match_a and (d_del or target_amt is not None) and not removed:
                    removed.append(it)
                else:
                    kept.append(it)
            if removed:
                self.state["expenses"] = kept
                self.save_state()
                r0 = removed[0]
                executed.append(f"已删除记录：{r0.get('date')} {CATEGORY_LABELS.get(r0['category'], '')} ¥{r0['amount']:.2f}")

        # 7. Modify amount e.g. "把6月30号的520改成555"
        m_mod = re.search(r"(\d+(?:\.\d{1,2})?)\s*元?\s*(?:改成|改为|变成)\s*(\d+(?:\.\d{1,2})?)", text)
        if m_mod:
            old_v, new_v = float(m_mod.group(1)), float(m_mod.group(2))
            d_mod = parse_any_date(text, default_year)
            for it in self.state["expenses"]:
                if abs(it["amount"] - old_v) < 0.01 and (not d_mod or it.get("date") == d_mod):
                    it["amount"] = round(new_v, 2)
                    self.save_state()
                    executed.append(f"已将 {it.get('date')} 的金额从 ¥{old_v:.2f} 修改为 **¥{new_v:.2f}**")
                    break

        # 8. Add new expense via natural language e.g. "加一笔 7月2日 高铁 武汉到珠海 463元"
        if not executed and "借" not in text:
            d_add = parse_any_date(text, default_year)
            # Strip date portion before matching amount
            stripped = re.sub(r"20\d{2}[年\.\-/]\d{1,2}[月\.\-/]\d{1,2}[日号]?", " ", text)
            stripped = re.sub(r"\d{1,2}月\d{1,2}[日号]?", " ", stripped)
            stripped = re.sub(r"(?<!\d)\d{1,2}[\.\-/]\d{1,2}(?!\d)", " ", stripped)
            m_amt = re.search(r"(\d+(?:\.\d{1,2})?)\s*元?", stripped)
            if d_add and m_amt:
                hints = parse_filename_hints(stripped, default_year)
                cat = hints.get("category") or "other"
                amt = float(m_amt.group(1))
                m_route = re.search(r"([\u4e00-\u9fa5]{2,6})\s*(?:到|至|-|—|→)\s*([\u4e00-\u9fa5]{2,6})", stripped)
                route = f"{m_route.group(1)}-{m_route.group(2)}" if m_route else ""
                item = self.add_manual_expense({
                    "date": d_add,
                    "category": cat,
                    "amount": amt,
                    "route": route,
                    "count": 1 if cat in ("flight", "train") else None,
                    "note": hints.get("note") or "",
                })
                executed.append(
                    f"已添加消费记录：**{item['date']} {CATEGORY_LABELS.get(cat, cat)} ¥{item['amount']:.2f}**"
                    + (f"（起止：{route}）" if route else "")
                )

        if executed:
            preview = build_table_preview(self.state["expenses"], self.state["meta"])
            return "；".join(executed) + f"。\n当前报销合计为 **¥{preview['totals']['row_total']:.2f}**。"

        # General status / Q&A fallback
        preview = build_table_preview(self.state["expenses"], self.state["meta"])
        return (
            f"当前报销表共有 **{len(self.state['expenses'])}** 笔明细（覆盖 **{len(preview['rows'])}** 天），"
            f"总金额 **¥{preview['totals']['row_total']:.2f}**。\n\n"
            "你可以这样对我下达指令：\n"
            "- *“报销人填张三”*\n"
            "- *“每天加 50 元餐补”* / *“6月25日借2000元”*\n"
            "- *“加一笔 6月29日 高铁 珠海到武汉 463 元”*\n"
            "- *“把出租车放到汽车列”* 或直接拖拽上传新票据！\n"
            "*(提示：如需启用豆包大模型自由问答与复杂视觉推理，请点击右上角「⚙️ 模型配置」填入火山方舟 36 位 UUID 格式的 API Key)*"
        )


SAMPLE_629_DIR = os.path.join(BASE_DIR, "6.29-7.2", "6.29-7.2")
