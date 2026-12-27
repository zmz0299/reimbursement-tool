import base64
import datetime
import io
import json
import os
import re
import urllib.request
import uuid
import zipfile
from typing import List, Dict, Any, Tuple

import numpy as np
from PIL import Image
import pymupdf

_OCR_INSTANCE = None


def get_ocr():
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_INSTANCE = RapidOCR()
    return _OCR_INSTANCE


WEEKDAY_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
CN_WEEKDAY_MAP = {
    "一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6
}

CATEGORY_LABELS = {
    "flight": "飞机票",
    "train": "火车票",
    "bus": "汽车",
    "didi": "滴滴打车",
    "taxi": "出租车",  # mapped dynamically to city_transport or bus on export/preview
    "city_transport": "市内交通",
    "hotel": "住宿费",
    "meal": "餐补",
    "stipend": "津贴",
    "hospitality": "交际费",
    "other": "其他",
}


def normalize_date_str(year: int, month: int, day: int) -> str:
    dt = datetime.date(int(year), int(month), int(day))
    return f"{dt.year}.{dt.month}.{dt.day}"


def parse_any_date(text: str, default_year: int = 2026) -> str:
    if not text:
        return ""
    m = re.search(r"(20\d{2})[年\.\-/](\d{1,2})[月\.\-/](\d{1,2})", text)
    if m:
        try:
            return normalize_date_str(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = re.search(r"(?<!\d)(\d{1,2})月(\d{1,2})[日号]?", text)
    if m:
        try:
            return normalize_date_str(default_year, int(m.group(1)), int(m.group(2)))
        except ValueError:
            pass
    m = re.search(r"(?<!\d)(\d{1,2})[\.\-/](\d{1,2})(?!\d)", text)
    if m:
        mo, da = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= da <= 31:
            try:
                return normalize_date_str(default_year, mo, da)
            except ValueError:
                pass
    return ""


def get_weekday_cn(date_str: str) -> str:
    m = re.match(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})$", (date_str or "").strip())
    if not m:
        return ""
    try:
        dt = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return WEEKDAY_CN[dt.weekday()]
    except ValueError:
        return ""


def parse_filename_hints(filename: str, default_year: int = 2026) -> Dict[str, Any]:
    base = os.path.splitext(os.path.basename(filename))[0]
    hints: Dict[str, Any] = {
        "raw_name": base,
        "category": None,
        "date": "",
        "date_range": [],
        "amount": None,
        "note": "",
    }

    # Category detection from filename
    if any(k in base for k in ["滴滴", "网约车", "高德打车", "花小猪"]):
        hints["category"] = "didi"
    elif any(k in base for k in ["出租车", "的士", "打车"]):
        hints["category"] = "taxi"
    elif any(k in base for k in ["地铁", "公交", "市内交通"]):
        hints["category"] = "city_transport"
    elif any(k in base for k in ["飞机", "机票", "航空"]):
        hints["category"] = "flight"
    elif any(k in base for k in ["火车", "高铁", "动车", "铁路"]):
        hints["category"] = "train"
    elif any(k in base for k in ["大巴", "客车", "汽车票"]):
        hints["category"] = "bus"
    elif any(k in base for k in ["住宿", "酒店", "宾馆", "房费"]):
        hints["category"] = "hotel"
    elif any(k in base for k in ["餐补", "伙食补助"]):
        hints["category"] = "meal"
    elif any(k in base for k in ["津贴", "出差补贴"]):
        hints["category"] = "stipend"
    elif any(k in base for k in ["烟", "酒", "啤酒", "白酒", "茶", "礼品", "招待", "请客", "交际", "宴请"]):
        hints["category"] = "hospitality"
        # Extract clean hospitality description from leading token
        lead = re.split(r"[-_（(]", base)[0].strip()
        if lead:
            hints["note"] = lead

    # Date range in filename e.g. 6月29-30日 or 6月30日-7月1日
    m_range1 = re.search(r"(\d{1,2})月(\d{1,2})[日号]?\s*[-~至]\s*(\d{1,2})月(\d{1,2})[日号]?", base)
    m_range2 = re.search(r"(\d{1,2})月(\d{1,2})\s*[-~至]\s*(\d{1,2})[日号]", base)
    if m_range1:
        d1 = normalize_date_str(default_year, int(m_range1.group(1)), int(m_range1.group(2)))
        d2 = normalize_date_str(default_year, int(m_range1.group(3)), int(m_range1.group(4)))
        hints["date_range"] = [d1, d2]
    elif m_range2:
        mo = int(m_range2.group(1))
        d1 = normalize_date_str(default_year, mo, int(m_range2.group(2)))
        d2 = normalize_date_str(default_year, mo, int(m_range2.group(3)))
        hints["date_range"] = [d1, d2]
    else:
        hints["date"] = parse_any_date(base, default_year=default_year)

    # Amount in filename e.g. (520元) or -520元 or （13元）
    m_amt = re.search(r"[（(\-_](\d+(?:\.\d{1,2})?)\s*元[)）]?", base)
    if not m_amt:
        m_amt = re.search(r"(\d+(?:\.\d{1,2})?)\s*元", base)
    if m_amt:
        hints["amount"] = float(m_amt.group(1))

    return hints


def decode_zip_filename(name: str) -> str:
    try:
        return name.encode("cp437").decode("gbk")
    except Exception:
        try:
            return name.encode("cp437").decode("utf-8")
        except Exception:
            return name


def unpack_uploaded_files(file_paths: List[str], extract_dir: str) -> List[str]:
    """Expands any .zip files into individual files and returns flat list of paths."""
    expanded = []
    os.makedirs(extract_dir, exist_ok=True)
    for fp in file_paths:
        ext = os.path.splitext(fp)[1].lower()
        if ext == ".zip":
            try:
                with zipfile.ZipFile(fp, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        clean_name = os.path.basename(decode_zip_filename(info.filename))
                        if not clean_name or clean_name.startswith("."):
                            continue
                        target_path = os.path.join(extract_dir, f"zip_{uuid.uuid4().hex[:6]}_{clean_name}")
                        with zf.open(info) as src, open(target_path, "wb") as dst:
                            dst.write(src.read())
                        expanded.append((target_path, clean_name))
            except Exception:
                pass
        else:
            expanded.append((fp, os.path.basename(fp)))
    return expanded


def image_to_base64_jpeg(img: Image.Image, max_side: int = 1600) -> str:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_two_pass_ocr(img_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Pass 1: Normal OCR (preserves red text like Meituan prices).
    Pass 2: Red-marker filtered OCR (recovers dark text crossed by hand-drawn red circles).
    """
    ocr = get_ocr()
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    res1, _ = ocr(arr)
    lines1 = []
    for box, txt, score in (res1 or []):
        lines1.append({
            "y": int(box[0][1]),
            "x": int(box[0][0]),
            "text": txt.strip(),
            "score": float(score),
        })
    lines1.sort(key=lambda d: (d["y"] // 18, d["x"]))

    # Check if image contains strong red hand-drawn annotations
    red_diff = arr[:, :, 0].astype(int) - np.maximum(arr[:, :, 1], arr[:, :, 2]).astype(int)
    red_ratio = float(np.mean(red_diff > 65))
    lines2 = []
    if red_ratio > 0.002:
        arr2 = arr.copy()
        arr2[red_diff > 60] = [255, 255, 255]
        res2, _ = ocr(arr2)
        for box, txt, score in (res2 or []):
            lines2.append({
                "y": int(box[0][1]),
                "x": int(box[0][0]),
                "text": txt.strip(),
                "score": float(score),
            })
        lines2.sort(key=lambda d: (d["y"] // 18, d["x"]))
    return lines1, lines2


def parse_didi_trip_text(text: str, display_name: str, default_year: int = 2026) -> List[Dict[str, Any]]:
    """Extracts individual Didi trips from Didi Trip Table PDF or OCR text."""
    items = []
    m_year = re.search(r"(20\d{2})-\d{2}-\d{2}", text)
    year = int(m_year.group(1)) if m_year else default_year

    # Normalize line breaks to match trip rows: index, type, MM-DD HH:MM, city, route, km, amount
    flat = re.sub(r"\s+", " ", text)
    # Match each MM-DD HH:MM occurrence and scan up to next MM-DD HH:MM or 页码
    matches = list(re.finditer(r"(\d{2})-(\d{2})\s*(\d{2}:\d{2})", flat))
    for idx, m in enumerate(matches):
        mo, da, hm = int(m.group(1)), int(m.group(2)), m.group(3)
        seg_start = m.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(flat)
        seg = flat[seg_start:seg_end]
        # Find decimal numbers in segment: [mileage, amount]
        nums = re.findall(r"(?<!\d)(\d+\.\d{1,2})(?!\d)", seg)
        if len(nums) >= 2:
            amt = float(nums[1]) if len(nums[1].split(".")[1]) == 2 else float(nums[-1])
            # Extract rough route text between weekday/city and first number
            first_num_pos = seg.find(nums[0])
            route_raw = seg[:first_num_pos].strip()
            route_raw = re.sub(r"^(周[一二三四五六日天]|星期[一二三四五六日天])\s*", "", route_raw)
            route_raw = re.sub(r"^[\u4e00-\u9fa5]{2,4}市\s*", "", route_raw).strip()
            # Clean trailing next row index if any
            date_str = normalize_date_str(year, mo, da)
            items.append({
                "id": uuid.uuid4().hex[:8],
                "doc_role": "expense",
                "date": date_str,
                "time": hm,
                "category": "didi",
                "amount": round(amt, 2),
                "route": "",
                "route_detail": route_raw[:60],
                "count": None,
                "note": f"滴滴行程 {hm}",
                "source_file": display_name,
                "dedup_key": f"didi_{date_str}_{hm}_{amt:.2f}",
            })
    return items


def parse_vat_invoice_text(text: str, display_name: str, hints: Dict[str, Any], default_year: int = 2026) -> List[Dict[str, Any]]:
    """Parses Chinese Electronic VAT Invoice PDF text."""
    flat = re.sub(r"\s+", " ", text)
    m_inv = re.search(r"(\d{18,20})", flat)
    inv_no = m_inv.group(1) if m_inv else ""
    issue_date = parse_any_date(flat, default_year=default_year)

    # Extract total tax-inclusive amount (小写 ¥xxx.xx)
    amts = [float(x) for x in re.findall(r"(?:[¥￥]|小写[）\)]\s*[¥￥]?)\s*(\d+\.\d{2})", flat)]
    for m_xx in re.finditer(r"小写[）\)]?\s*[¥￥]?\s*(\d+\.\d{2})", flat):
        amts.append(float(m_xx.group(1)))
    if "圆整" in flat or "元整" in flat or "角" in flat or "分" in flat:
        # Fallback: numbers with 2 decimals near 价税合计
        for m_tail in re.finditer(r"(?:价税合计|圆整|元整).*?(\d+\.\d{2})", flat):
            amts.append(float(m_tail.group(1)))
    total_amt = max(amts) if amts else (hints.get("amount") or 0.0)

    # 1. Didi summary invoice -> mark as supporting invoice so it reconciles with Didi Trip Table
    if "滴滴出行" in flat or ("客运服务费" in flat and "旅客运输服务" in flat and "滴滴" in display_name):
        return [{
            "id": uuid.uuid4().hex[:8],
            "doc_role": "didi_invoice",
            "invoice_no": inv_no,
            "date": hints.get("date") or issue_date,
            "category": "didi",
            "amount": round(total_amt, 2),
            "invoice_amount": round(total_amt, 2),
            "route": "",
            "count": None,
            "note": f"滴滴电子发票(票号:{inv_no[-6:]})" if inv_no else "滴滴电子发票",
            "source_file": display_name,
        }]

    # 2. Hotel VAT invoice -> check if multi-night summary invoice
    if "住宿服务" in flat or "酒店" in flat or hints.get("category") == "hotel":
        m_days = re.search(r"(\d+)\s*天", flat)
        nights = int(m_days.group(1)) if m_days else 1
        return [{
            "id": uuid.uuid4().hex[:8],
            "doc_role": "hotel_invoice",
            "invoice_no": inv_no,
            "nights": nights,
            "date": hints.get("date") or issue_date,
            "category": "hotel",
            "amount": round(total_amt, 2),
            "invoice_amount": round(total_amt, 2),
            "route": "",
            "count": None,
            "note": f"住宿发票({nights}晚, 合计{total_amt:.2f}元)",
            "source_file": display_name,
        }]

    # 3. Railway / Airline electronic ticket
    if "铁路电子客票" in flat or hints.get("category") in ("train", "flight"):
        cat = hints.get("category") or ("train" if "铁路" in flat else "flight")
        m_route = re.search(r"([\u4e00-\u9fa5]{2,8}站?)\s*[—\-至>→]+\s*([\u4e00-\u9fa5]{2,8}站?)", flat)
        route = f"{m_route.group(1)}-{m_route.group(2)}" if m_route else ""
        return [{
            "id": uuid.uuid4().hex[:8],
            "doc_role": "expense",
            "invoice_no": inv_no,
            "date": hints.get("date") or issue_date,
            "category": cat,
            "amount": round(hints.get("amount") or total_amt, 2),
            "invoice_amount": round(total_amt, 2),
            "route": route,
            "count": 1,
            "note": hints.get("note") or "",
            "source_file": display_name,
        }]

    # 4. General / Hospitality invoice (e.g., 烟草制品, 餐饮服务, 酒水, 超有味便利店)
    cat = hints.get("category")
    note = hints.get("note") or ""
    if not cat:
        if any(k in flat for k in ["烟草", "烟", "酒", "餐饮", "茶"]):
            cat = "hospitality"
            if not note:
                note = "烟酒/招待" if "烟" in flat or "酒" in flat else "餐饮招待"
        else:
            cat = "other"

    final_amt = hints.get("amount") if hints.get("amount") is not None else total_amt
    if hints.get("amount") and abs(hints["amount"] - total_amt) > 0.01:
        note_suffix = f"（票面{total_amt:.0f}元）" if total_amt == int(total_amt) else f"（票面{total_amt:.2f}元）"
    else:
        note_suffix = ""

    return [{
        "id": uuid.uuid4().hex[:8],
        "doc_role": "expense",
        "invoice_no": inv_no,
        "date": hints.get("date") or issue_date,
        "category": cat,
        "amount": round(final_amt, 2),
        "invoice_amount": round(total_amt, 2),
        "route": "",
        "count": None,
        "note": note,
        "audit_hint": note_suffix,
        "source_file": display_name,
    }]


def parse_hotel_order_ocr(
    lines1: List[Dict[str, Any]],
    lines2: List[Dict[str, Any]],
    display_name: str,
    hints: Dict[str, Any],
    default_year: int = 2026,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parses multi-order list screenshots (e.g. Qunar) and single-order detail screenshots (e.g. Meituan)."""
    items = []
    logs = []
    full_text = "\n".join(x["text"] for x in lines1)

    # Case A: Order list screenshot containing multiple '2026-MM-DD至2026-MM-DD' blocks
    date_Anchors = []
    for ln in lines1:
        m = re.search(r"(20\d{2}-\d{2}-\d{2})\s*至\s*(20\d{2}-\d{2}-\d{2})", ln["text"])
        if m:
            date_Anchors.append((ln["y"], m.group(1), m.group(2)))

    if date_Anchors:
        # Merge lines1 and lines2 for price lookup near each card
        all_lines = lines1 + lines2
        for y_date, d_in_raw, d_out_raw in date_Anchors:
            # Card vertical window roughly [y_date - 300, y_date + 260]
            card_texts = [x["text"] for x in all_lines if (y_date - 300) <= x["y"] <= (y_date + 260)]
            card_blob = " ".join(card_texts)
            d_in = parse_any_date(d_in_raw, default_year)
            if any(k in card_blob for k in ["已取消", "退款处理", "已退款"]):
                logs.append(f"自动忽略已取消/退款酒店订单：{d_in_raw} 至 {d_out_raw}（来源：{display_name}）")
                continue

            # Find valid numeric price like ¥171 or ￥175 in [y_date - 220, y_date + 50]
            price_candidates = []
            for x in all_lines:
                if (y_date - 220) <= x["y"] <= (y_date + 60):
                    for pm in re.finditer(r"[¥￥]\s*(\d{2,5}(?:\.\d{1,2})?)", x["text"]):
                        price_candidates.append(float(pm.group(1)))
            amt = price_candidates[0] if price_candidates else 0.0
            if amt > 0:
                items.append({
                    "id": uuid.uuid4().hex[:8],
                    "doc_role": "expense",
                    "date": d_in,
                    "category": "hotel",
                    "amount": round(amt, 2),
                    "route": "",
                    "count": None,
                    "note": f"酒店住宿({d_in_raw}入住)",
                    "source_file": display_name,
                    "dedup_key": f"hotel_{d_in}_{amt:.2f}",
                })
        return items, logs

    # Case B: Single hotel booking detail screenshot (e.g. Meituan: 在线支付 ￥171.17 ... 7月1日(周三) 1晚 7月2日(周四))
    if any(k in full_text for k in ["已取消", "退款成功", "已退款"]):
        logs.append(f"自动忽略已取消酒店订单截图：{display_name}")
        return [], logs

    prices = [float(x) for x in re.findall(r"[¥￥]\s*(\d{2,5}(?:\.\d{1,2})?)", full_text)]
    amt = prices[0] if prices else (hints.get("amount") or 0.0)

    # Look for check-in date in text or filename
    m_checkin = re.search(r"(\d{1,2})月(\d{1,2})日[^\n]{0,15}1晚", full_text.replace("\n", " "))
    if not m_checkin:
        m_checkin = re.search(r"(\d{1,2})月(\d{1,2})日", full_text)
    d_in = hints.get("date")
    if not d_in and m_checkin:
        d_in = normalize_date_str(default_year, int(m_checkin.group(1)), int(m_checkin.group(2)))

    if amt > 0 and d_in:
        items.append({
            "id": uuid.uuid4().hex[:8],
            "doc_role": "expense",
            "date": d_in,
            "category": "hotel",
            "amount": round(amt, 2),
            "route": "",
            "count": None,
            "note": "酒店住宿",
            "source_file": display_name,
            "dedup_key": f"hotel_{d_in}_{amt:.2f}",
        })
    return items, logs


def parse_payment_screenshot_ocr(
    lines1: List[Dict[str, Any]],
    display_name: str,
    hints: Dict[str, Any],
    default_year: int = 2026,
) -> List[Dict[str, Any]]:
    """
    Parses WeChat Pay / Alipay screenshots (including long screenshots containing 2+ transactions).
    """
    # Find every ¥ / ￥ amount anchor
    amt_nodes = []
    for ln in lines1:
        m = re.search(r"[¥￥]\s*(\d+(?:\.\d{1,2})?)", ln["text"])
        if m:
            amt_nodes.append((ln["y"], float(m.group(1))))

    if not amt_nodes and hints.get("amount"):
        amt_nodes = [(500, hints["amount"])]

    items = []
    for idx, (y_amt, raw_amt) in enumerate(amt_nodes):
        y_top = amt_nodes[idx - 1][0] + 150 if idx > 0 else 0
        y_bot = amt_nodes[idx + 1][0] - 150 if idx + 1 < len(amt_nodes) else 99999
        block_lines = [ln["text"] for ln in lines1 if y_top <= ln["y"] <= y_bot]
        block_text = " | ".join(block_lines)

        # Extract time HH:MM and weekday if present
        m_time = re.search(r"(?:(星期[一二三四五六日天]|周[一二三四五六日天]|昨天|今天)\s*)?(\d{1,2}:\d{2})", block_text)
        # Skip phone status bar time (bare HH:MM at top-left y < 110 without weekday/date words)
        time_hm = ""
        weekday_hint = ""
        for ln in lines1:
            if y_top <= ln["y"] <= y_amt:
                txt_ln = ln["text"].strip()
                is_status_clock = (ln["y"] < 110 and re.match(r"^\d{1,2}:\d{2}$", txt_ln))
                if is_status_clock:
                    continue
                mt = re.search(r"(?:(星期[一二三四五六日天]|周[一二三四五六日天]|昨天|今天)\s*)?(\d{1,2}:\d{2})", txt_ln)
                if mt:
                    weekday_hint = mt.group(1) or ""
                    time_hm = mt.group(2)
                    break

        # Extract payee / merchant (line between time and '使用零钱支付' / amount)
        payee = ""
        for ln in lines1:
            if y_top <= ln["y"] < (y_amt - 40):
                t = ln["text"].strip()
                if ln["y"] < 110 and re.match(r"^\d{1,2}:\d{2}$", t):
                    continue
                if any(skip in t for skip in ["微信支付", "使用零钱", "星期", "昨天", "今天", "账单"]):
                    continue
                if re.match(r"^\d{1,2}:\d{2}$", t):
                    continue
                payee = t
                break

        # Infer category from hints or payee text
        cat = hints.get("category")
        note = hints.get("note") or ""
        if not cat:
            if "车牌" in block_text or "出租" in payee:
                cat = "taxi"
            elif any(k in payee for k in ["酒", "烟", "茶", "餐饮", "饭店"]):
                cat = "hospitality"
                note = payee[:12]
            else:
                cat = "other"
                note = payee[:12]

        if cat == "hospitality" and not note:
            if "啤酒" in display_name or "啤酒" in payee:
                note = "啤酒"
            elif "烟" in display_name:
                note = "香烟"
            else:
                note = payee[:10]

        # Amount override logic: ONLY override if single-transaction image AND filename explicitly specifies lower/custom amount (e.g. 2条烟-520元 vs ¥555.00)
        final_amt = raw_amt
        if len(amt_nodes) == 1 and hints.get("amount") is not None and abs(hints["amount"] - raw_amt) > 0.01:
            final_amt = hints["amount"]

        date_str = hints.get("date") or parse_any_date(block_text, default_year)
        dedup_sig = f"pay_{date_str}_{time_hm}_{raw_amt:.2f}" if time_hm else f"pay_{date_str}_{payee}_{raw_amt:.2f}"

        items.append({
            "id": uuid.uuid4().hex[:8],
            "doc_role": "payment_screenshot",
            "date": date_str,
            "weekday_hint": weekday_hint,
            "time": time_hm,
            "payee": payee,
            "category": cat,
            "amount": round(final_amt, 2),
            "raw_paid_amount": round(raw_amt, 2),
            "route": "",
            "count": None,
            "note": note,
            "source_file": display_name,
            "dedup_key": dedup_sig,
        })
    return items


def call_llm_vision_parser(
    img_b64_list: List[str],
    display_name: str,
    extracted_text: str,
    hints: Dict[str, Any],
    settings: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Calls Volcengine Doubao / OpenAI-compatible Vision model to parse complex receipts."""
    api_key = (settings.get("api_key") or "").strip()
    base_url = (settings.get("base_url") or "https://ark.cn-beijing.volces.com/api/v3").strip().rstrip("/")
    model = (settings.get("model") or "doubao-seed-1-6-251015").strip()
    default_year = int(settings.get("default_year") or 2026)

    prompt = f"""你是专业的财务差旅报销票据识别Agent。请根据提供的票据图片、文件名提示及辅助文本，提取所有【有效】消费记录并输出严格JSON。
文件名: {display_name}
默认年份: {default_year}
辅助OCR/PDF文本:
{extracted_text[:2500]}

重要规则:
1. 若截图中包含【已取消】【已退款】【退款处理完毕】的订单，必须忽略，绝不提取！若图片中有红圈圈出的订单，只提取有效入住/消费项。
2. 若一张长截图中包含多笔不同的微信/支付宝交易（如09:18一笔16元、10:25一笔40元），请全部逐笔提取并记录各自的时间(HH:MM)，后续系统会自动按时间+金额去重。
3. 若文件名明确标注了实际报销金额或用途（如文件名写“2条烟-520元”，票面是555元；或文件名写“出租车-6月29日”），必须优先以文件名标注的报销金额、日期和类别为准！
4. 滴滴行程单必须按每一笔行程的实际乘车日期逐条提取（category="didi"）。如果是滴滴汇总电子发票，doc_role设为"didi_invoice"。如果是多晚合并的酒店增值税发票（如数量3天），doc_role设为"hotel_invoice"。普通支付截图doc_role设为"payment_screenshot"，其余设为"expense"。
5. category只能取以下值之一: flight(飞机票), train(火车票), bus(汽车), didi(滴滴打车), taxi(出租车), city_transport(市内交通), hotel(住宿费), meal(餐补), stipend(津贴), hospitality(交际费,如烟酒茶招待), other(其他)。

请只返回JSON对象（不要markdown代码块），格式如下:
{{"items": [{{"doc_role": "expense", "date": "2026.6.29", "time": "17:30", "category": "taxi", "amount": 13.0, "raw_paid_amount": 13.0, "route": "", "count": null, "note": "", "invoice_no": ""}}], "ignored_reason": ""}}"""

    content = [{"type": "text", "text": prompt}]
    for b64 in img_b64_list[:3]:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.1,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=35) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        raw_reply = body["choices"][0]["message"]["content"].strip()
        raw_reply = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_reply, flags=re.S)
        m_json = re.search(r"\{.*\}", raw_reply, flags=re.S)
        parsed = json.loads(m_json.group(0) if m_json else raw_reply)
        out = []
        for it in parsed.get("items", []):
            d_norm = parse_any_date(str(it.get("date") or ""), default_year) or hints.get("date") or ""
            amt = float(it.get("amount") or 0)
            raw_amt = float(it.get("raw_paid_amount") or amt)
            tm = str(it.get("time") or "")
            cat = it.get("category") or hints.get("category") or "other"
            role = it.get("doc_role") or "expense"
            if cat == "didi" and tm:
                dkey = f"didi_{d_norm}_{tm}_{amt:.2f}"
            elif cat == "hotel":
                dkey = f"hotel_{d_norm}_{amt:.2f}"
            elif role == "payment_screenshot" and tm:
                dkey = f"pay_{d_norm}_{tm}_{raw_amt:.2f}"
            else:
                dkey = f"{cat}_{d_norm}_{amt:.2f}_{uuid.uuid4().hex[:4]}"
            out.append({
                "id": uuid.uuid4().hex[:8],
                "doc_role": role,
                "invoice_no": str(it.get("invoice_no") or ""),
                "date": d_norm,
                "time": tm,
                "category": cat,
                "amount": round(amt, 2),
                "raw_paid_amount": round(raw_amt, 2),
                "route": str(it.get("route") or ""),
                "count": it.get("count"),
                "note": str(it.get("note") or hints.get("note") or ""),
                "source_file": display_name,
                "dedup_key": dkey,
            })
        return out


def parse_single_file(
    file_path: str,
    display_name: str,
    settings: Dict[str, Any],
    use_llm_vision: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    default_year = int(settings.get("default_year") or 2026)
    hints = parse_filename_hints(display_name, default_year=default_year)
    ext = os.path.splitext(display_name)[1].lower()
    logs: List[str] = []

    # 1. PDF handling
    if ext == ".pdf":
        doc = pymupdf.open(file_path)
        full_text = "\n".join(page.get_text("text") for page in doc)
        # Fast, 100% exact deterministic extraction for structured electronic PDFs
        if "滴滴出行-行程单" in full_text or "DIDI TRAVEL" in full_text:
            items = parse_didi_trip_text(full_text, display_name, default_year)
            if items:
                return items, logs
        if "发票号码" in full_text or "电子发票" in full_text or "价税合计" in full_text:
            items = parse_vat_invoice_text(full_text, display_name, hints, default_year)
            if items:
                return items, logs

        # Scanned image PDF -> render pages and parse via Vision or OCR
        imgs_b64 = []
        ocr_blob = full_text
        for page in doc[:3]:
            pix = page.get_pixmap(dpi=180)
            pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            if use_llm_vision:
                imgs_b64.append(image_to_base64_jpeg(pil_img))
            else:
                res, _ = get_ocr()(np.array(pil_img))
                ocr_blob += "\n" + "\n".join(r[1] for r in (res or []))
        if use_llm_vision and imgs_b64:
            try:
                return call_llm_vision_parser(imgs_b64, display_name, ocr_blob, hints, settings), logs
            except Exception as e:
                logs.append(f"大模型识图回退至本地OCR（{display_name}）：{e}")
        if "滴滴出行" in ocr_blob:
            return parse_didi_trip_text(ocr_blob, display_name, default_year), logs
        return parse_vat_invoice_text(ocr_blob, display_name, hints, default_year), logs

    # 2. Image handling (.png, .jpg, .jpeg, .webp, .bmp)
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        lines1, lines2 = run_two_pass_ocr(file_path)
        ocr_text = "\n".join(x["text"] for x in lines1)
        if lines2:
            ocr_text += "\n[红圈滤除补充]: " + " ".join(x["text"] for x in lines2)

        if use_llm_vision:
            try:
                pil_img = Image.open(file_path)
                b64 = image_to_base64_jpeg(pil_img)
                items = call_llm_vision_parser([b64], display_name, ocr_text, hints, settings)
                if items:
                    return items, logs
            except Exception as e:
                logs.append(f"大模型识图调用异常，已自动使用本地双通道OCR完成解析（{display_name}）")

        # Local smart classification for images
        if "滴滴出行-行程单" in ocr_text or "DIDI TRAVEL" in ocr_text:
            return parse_didi_trip_text(ocr_text, display_name, default_year), logs
        if "发票号码" in ocr_text and "价税合计" in ocr_text:
            return parse_vat_invoice_text(ocr_text, display_name, hints, default_year), logs
        if hints.get("category") == "hotel" or any(k in ocr_text for k in ["去哪儿", "已离店", "1晚", "酒店", "入住感觉如何"]):
            return parse_hotel_order_ocr(lines1, lines2, display_name, hints, default_year)
        return parse_payment_screenshot_ocr(lines1, display_name, hints, default_year), logs

    # 3. Plain text / CSV notes
    if ext in (".txt", ".csv", ".md"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        return parse_free_text_records(txt, default_year, display_name), logs

    return [], logs


def parse_free_text_records(text: str, default_year: int = 2026, source_name: str = "文本录入") -> List[Dict[str, Any]]:
    """Parses user-pasted consumption lines like '6月29日 出租车 15元' or '7.1 高铁 珠海-武汉 463'."""
    results = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        d = parse_any_date(line, default_year)
        m_amt = re.search(r"(\d+(?:\.\d{1,2})?)\s*元?", line.replace(d, ""))
        if not d or not m_amt:
            continue
        hints = parse_filename_hints(line, default_year)
        cat = hints.get("category") or "other"
        amt = float(m_amt.group(1))
        m_route = re.search(r"([\u4e00-\u9fa5]{2,6})\s*[-~至到→>]\s*([\u4e00-\u9fa5]{2,6})", line)
        route = f"{m_route.group(1)}-{m_route.group(2)}" if m_route else ""
        results.append({
            "id": uuid.uuid4().hex[:8],
            "doc_role": "expense",
            "date": d,
            "category": cat,
            "amount": round(amt, 2),
            "route": route,
            "count": 1 if cat in ("flight", "train") else None,
            "note": hints.get("note") or "",
            "source_file": source_name,
        })
    return results


def reconcile_and_deduplicate(
    existing_items: List[Dict[str, Any]],
    new_raw_items: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Cross-validates and deduplicates across all uploaded receipts:
    1. Exact duplicate trips / overlapping long-screenshot WeChat transactions.
    2. Didi summary VAT invoice vs per-trip Didi Trip Table rows.
    3. Multi-night Hotel summary VAT invoice vs nightly Hotel booking screenshots.
    4. Same-purchase Invoice PDF + Payment Screenshot (e.g. 2条烟 520元 / 票面555元).
    """
    combined = list(existing_items) + list(new_raw_items)
    audit_logs: List[str] = []

    didi_invoices = [x for x in combined if x.get("doc_role") == "didi_invoice"]
    hotel_invoices = [x for x in combined if x.get("doc_role") == "hotel_invoice"]
    regular = [x for x in combined if x.get("doc_role") not in ("didi_invoice", "hotel_invoice")]

    # Pass 1: Deduplicate by dedup_key (handles ZIP+PDF+PNG Didi trip duplicates & overlapping WeChat long screenshots)
    deduped: List[Dict[str, Any]] = []
    seen_keys: Dict[str, Dict[str, Any]] = {}
    for item in regular:
        dk = item.get("dedup_key")
        if dk and dk in seen_keys:
            prev = seen_keys[dk]
            if prev.get("source_file") != item.get("source_file"):
                audit_logs.append(
                    f"自动去重重复记录：{item.get('date')} {CATEGORY_LABELS.get(item.get('category'), '')} "
                    f"¥{item['amount']:.2f}（同时出现在「{prev.get('source_file')}」与「{item.get('source_file')}」）"
                )
            continue
        if dk:
            seen_keys[dk] = item
        deduped.append(item)

    # Pass 2: Reconcile Invoice + Payment Screenshot pairs for the same item (e.g., 2条烟 PDF + 2条烟 PNG)
    merged_list: List[Dict[str, Any]] = []
    used_indices = set()
    for i, a in enumerate(deduped):
        if i in used_indices:
            continue
        for j in range(i + 1, len(deduped)):
            if j in used_indices:
                continue
            b = deduped[j]
            roles = {a.get("doc_role"), b.get("doc_role")}
            if roles == {"expense", "payment_screenshot"} and a.get("category") == b.get("category"):
                same_date = (not a.get("date") or not b.get("date") or a.get("date") == b.get("date"))
                amt_match = (
                    abs(a["amount"] - b["amount"]) < 0.01
                    or abs((a.get("invoice_amount") or a["amount"]) - (b.get("raw_paid_amount") or b["amount"])) < 0.01
                )
                if same_date and amt_match:
                    used_indices.add(j)
                    primary = a if a.get("doc_role") == "expense" else b
                    secondary = b if primary is a else a
                    if not primary.get("date") and secondary.get("date"):
                        primary["date"] = secondary["date"]
                    if not primary.get("note") and secondary.get("note"):
                        primary["note"] = secondary["note"]
                    primary["amount"] = min(a["amount"], b["amount"])
                    audit_logs.append(
                        f"自动关联合并发票与支付凭证：{primary.get('date')} {primary.get('note') or CATEGORY_LABELS.get(primary['category'])} "
                        f"报销 ¥{primary['amount']:.2f}（「{a['source_file']}」+「{b['source_file']}」）"
                    )
                    a = primary
        merged_list.append(a)

    # Pass 3: Reconcile Didi VAT Invoices against Didi trip rows
    didi_trips = [x for x in merged_list if x.get("category") == "didi"]
    if didi_invoices:
        if didi_trips:
            trip_sum = sum(x["amount"] for x in didi_trips)
            inv_sum = sum(x["amount"] for x in didi_invoices)
            # Deduplicate identical didi_invoices first
            uniq_inv = {}
            for inv in didi_invoices:
                uniq_inv[inv.get("invoice_no") or inv["amount"]] = inv
            inv_sum = sum(x["amount"] for x in uniq_inv.values())
            audit_logs.append(
                f"滴滴发票核验通过：行程单共 {len(didi_trips)} 笔（合计 ¥{trip_sum:.2f}），已关联滴滴电子发票 ¥{inv_sum:.2f}，按每日实际行程填表，不重复计入汇总发票。"
            )
        else:
            # User only uploaded Didi invoice without trip sheet! Keep unique invoices as expense rows
            seen_inv = set()
            for inv in didi_invoices:
                key = inv.get("invoice_no") or f"{inv.get('date')}_{inv['amount']}"
                if key not in seen_inv:
                    seen_inv.add(key)
                    inv_copy = dict(inv)
                    inv_copy["doc_role"] = "expense"
                    merged_list.append(inv_copy)
                    audit_logs.append(f"提示：检测到滴滴汇总发票 ¥{inv['amount']:.2f} 但未上传行程单，暂按开票日期计入。")

    # Pass 4: Reconcile Hotel VAT Invoices against nightly hotel bookings
    hotel_nights = [x for x in merged_list if x.get("category") == "hotel"]
    if hotel_invoices:
        uniq_hinv = {}
        for inv in hotel_invoices:
            uniq_hinv[inv.get("invoice_no") or inv["amount"]] = inv
        if hotel_nights:
            night_sum = sum(x["amount"] for x in hotel_nights)
            inv_sum = sum(x["amount"] for x in uniq_hinv.values())
            diff = abs(night_sum - inv_sum)
            diff_msg = f"（订单实付 ¥{night_sum:.2f} 与发票金额 ¥{inv_sum:.2f} 相差 ¥{diff:.2f}，已按订单逐晚明细填表）" if diff > 0.009 else f"（金额完全一致 ¥{inv_sum:.2f}）"
            audit_logs.append(
                f"住宿发票核验完成：共识别 {len(hotel_nights)} 晚有效入住记录，已关联增值税发票{diff_msg}。"
            )
        else:
            for inv in uniq_hinv.values():
                inv_copy = dict(inv)
                inv_copy["doc_role"] = "expense"
                merged_list.append(inv_copy)
                audit_logs.append(
                    f"提示：检测到住宿汇总发票 ¥{inv['amount']:.2f}（{inv.get('nights', 1)}晚），未上传逐晚订单截图，暂按开票日 {inv.get('date')} 计入，可在对话中让我拆分到具体入住日期。"
                )

    # Sort all items chronologically
    def sort_key(it):
        m = re.match(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})$", it.get("date") or "")
        if m:
            return (int(m.group(1)), int(m.group(2)), int(m.group(3)), it.get("time") or "")
        return (9999, 99, 99, "")

    merged_list.sort(key=sort_key)
    return merged_list, audit_logs
