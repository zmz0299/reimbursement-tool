import datetime
import os
import re
import shutil
import threading
from typing import List, Dict, Any

from .config import TEMPLATE_PATH
from .parser_engine import get_weekday_cn

_EXCEL_LOCK = threading.Lock()


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    s = f"{val:.2f}".rstrip("0").rstrip(".")
    return s


def _make_cell_amount(amounts: List[float]) -> Dict[str, Any]:
    if not amounts:
        return {"value": None, "formula": "", "display": ""}
    total = round(sum(amounts), 2)
    if len(amounts) == 1:
        return {"value": total, "formula": "", "display": _fmt_num(total)}
    expr = "=" + "+".join(_fmt_num(a) for a in amounts)
    return {"value": total, "formula": expr, "display": _fmt_num(total)}


def _join_unique(texts: List[str], sep: str = "、") -> str:
    out = []
    for t in texts:
        clean = (t or "").strip()
        if clean and clean not in out:
            out.append(clean)
    return sep.join(out)


def _date_sort_tuple(d_str: str):
    m = re.match(r"^(\d{4})\.(\d{1,2})\.(\d{1,2})$", (d_str or "").strip())
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    return (9999, 99, 99)


def build_table_preview(expenses: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregates individual expense records by calendar date into the exact 21-column structure
    of `差旅费报销明细表(2026模版) .xls`.
    """
    taxi_mode = meta.get("taxi_category") or "city_transport"
    # Group by date
    by_date: Dict[str, List[Dict[str, Any]]] = {}
    undated: List[Dict[str, Any]] = []
    for item in expenses:
        d = (item.get("date") or "").strip()
        if not d:
            undated.append(item)
            continue
        by_date.setdefault(d, []).append(item)

    sorted_dates = sorted(by_date.keys(), key=_date_sort_tuple)

    # Apply automatic daily meal / stipend if configured and not already manually added on that date
    daily_meal = float(meta.get("daily_meal") or 0)
    daily_stipend = float(meta.get("daily_stipend") or 0)

    rows = []
    col_totals = {
        "flight": 0.0,
        "train": 0.0,
        "bus": 0.0,
        "didi": 0.0,
        "city_transport": 0.0,
        "hotel": 0.0,
        "meal": 0.0,
        "stipend": 0.0,
        "hospitality": 0.0,
        "other": 0.0,
        "row_total": 0.0,
    }

    for d in sorted_dates:
        day_items = by_date[d]
        buckets: Dict[str, List[Dict[str, Any]]] = {
            "flight": [],
            "train": [],
            "bus": [],
            "didi": [],
            "city_transport": [],
            "hotel": [],
            "meal": [],
            "stipend": [],
            "hospitality": [],
            "other": [],
        }
        for it in day_items:
            cat = it.get("category") or "other"
            if cat == "taxi":
                target_cat = "bus" if taxi_mode in ("bus", "rename_bus_to_taxi") else "city_transport"
            elif cat in buckets:
                target_cat = cat
            else:
                target_cat = "other"
            buckets[target_cat].append(it)

        meal_amts = [float(x["amount"]) for x in buckets["meal"]]
        if not meal_amts and daily_meal > 0:
            meal_amts = [daily_meal]

        stipend_amts = [float(x["amount"]) for x in buckets["stipend"]]
        if not stipend_amts and daily_stipend > 0:
            stipend_amts = [daily_stipend]

        row_cells = {
            "date": d,
            "weekday": get_weekday_cn(d),
            "flight_amt": _make_cell_amount([float(x["amount"]) for x in buckets["flight"]]),
            "flight_route": _join_unique([x.get("route", "") for x in buckets["flight"]], " / "),
            "flight_count": sum(int(x.get("count") or 1) for x in buckets["flight"]) if buckets["flight"] else None,
            "train_amt": _make_cell_amount([float(x["amount"]) for x in buckets["train"]]),
            "train_route": _join_unique([x.get("route", "") for x in buckets["train"]], " / "),
            "train_count": sum(int(x.get("count") or 1) for x in buckets["train"]) if buckets["train"] else None,
            "bus_amt": _make_cell_amount([float(x["amount"]) for x in buckets["bus"]]),
            "bus_route": _join_unique([x.get("route", "") for x in buckets["bus"]], " / "),
            "didi_amt": _make_cell_amount([float(x["amount"]) for x in buckets["didi"]]),
            "didi_route": _join_unique([x.get("route", "") for x in buckets["didi"]], " / "),
            "city_amt": _make_cell_amount([float(x["amount"]) for x in buckets["city_transport"]]),
            "hotel_amt": _make_cell_amount([float(x["amount"]) for x in buckets["hotel"]]),
            "meal_amt": _make_cell_amount(meal_amts),
            "stipend_amt": _make_cell_amount(stipend_amts),
            "hosp_amt": _make_cell_amount([float(x["amount"]) for x in buckets["hospitality"]]),
            "hosp_note": _join_unique([x.get("note", "") for x in buckets["hospitality"]]),
            "other_amt": _make_cell_amount([float(x["amount"]) for x in buckets["other"]]),
            "other_note": _join_unique([x.get("note", "") for x in buckets["other"]]),
        }

        day_sum = round(
            sum(
                (row_cells[k]["value"] or 0.0)
                for k in [
                    "flight_amt", "train_amt", "bus_amt", "didi_amt",
                    "city_amt", "hotel_amt", "meal_amt", "stipend_amt",
                    "hosp_amt", "other_amt"
                ]
            ),
            2,
        )
        row_cells["row_total"] = day_sum
        rows.append(row_cells)

        col_totals["flight"] = round(col_totals["flight"] + (row_cells["flight_amt"]["value"] or 0.0), 2)
        col_totals["train"] = round(col_totals["train"] + (row_cells["train_amt"]["value"] or 0.0), 2)
        col_totals["bus"] = round(col_totals["bus"] + (row_cells["bus_amt"]["value"] or 0.0), 2)
        col_totals["didi"] = round(col_totals["didi"] + (row_cells["didi_amt"]["value"] or 0.0), 2)
        col_totals["city_transport"] = round(col_totals["city_transport"] + (row_cells["city_amt"]["value"] or 0.0), 2)
        col_totals["hotel"] = round(col_totals["hotel"] + (row_cells["hotel_amt"]["value"] or 0.0), 2)
        col_totals["meal"] = round(col_totals["meal"] + (row_cells["meal_amt"]["value"] or 0.0), 2)
        col_totals["stipend"] = round(col_totals["stipend"] + (row_cells["stipend_amt"]["value"] or 0.0), 2)
        col_totals["hospitality"] = round(col_totals["hospitality"] + (row_cells["hosp_amt"]["value"] or 0.0), 2)
        col_totals["other"] = round(col_totals["other"] + (row_cells["other_amt"]["value"] or 0.0), 2)
        col_totals["row_total"] = round(col_totals["row_total"] + day_sum, 2)

    bus_header = "出租车" if taxi_mode == "rename_bus_to_taxi" else "汽车"

    return {
        "claimant_name": meta.get("claimant_name") or "",
        "taxi_category": taxi_mode,
        "bus_header": bus_header,
        "rows": rows,
        "undated_count": len(undated),
        "totals": col_totals,
        "cash_advances": meta.get("cash_advances") or [],
    }


def _write_amt_cell(sh, row_idx: int, col_idx: int, cell_obj: Dict[str, Any]):
    if not cell_obj or cell_obj["value"] is None:
        sh.Cells(row_idx, col_idx).Value = None
        return
    if cell_obj["formula"]:
        sh.Cells(row_idx, col_idx).Formula = cell_obj["formula"]
    else:
        sh.Cells(row_idx, col_idx).Value = cell_obj["value"]


def export_to_xls(
    expenses: List[Dict[str, Any]],
    meta: Dict[str, Any],
    output_dir: str,
    template_path: str = None,
) -> str:
    """
    Fills `差旅费报销明细表(2026模版) .xls` preserving 100% original borders, merges, fonts,
    and formulas (`=12+13`, `=SUM(...)`), dynamically inserting rows if days > 4.
    """
    tpl = template_path or TEMPLATE_PATH
    if not os.path.exists(tpl):
        raise FileNotFoundError(f"找不到报销模板文件: {tpl}")

    preview = build_table_preview(expenses, meta)
    rows = preview["rows"]
    os.makedirs(output_dir, exist_ok=True)

    date_span = ""
    if rows:
        d_first = rows[0]["date"].split(".", 1)[-1]
        d_last = rows[-1]["date"].split(".", 1)[-1]
        date_span = f"{d_first}-{d_last}" if d_first != d_last else d_first
    else:
        date_span = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    name_tag = f"_{preview['claimant_name']}" if preview["claimant_name"] else ""
    out_filename = f"差旅费报销明细表{date_span}{name_tag}.xls"
    out_path = os.path.abspath(os.path.join(output_dir, out_filename))
    # If file is currently locked in Excel, add timestamp suffix
    if os.path.exists(out_path):
        try:
            os.remove(out_path)
        except PermissionError:
            ts = datetime.datetime.now().strftime("%H%M%S")
            out_path = os.path.abspath(os.path.join(output_dir, f"差旅费报销明细表{date_span}{name_tag}_{ts}.xls"))

    shutil.copy2(tpl, out_path)

    import pythoncom
    import win32com.client

    with _EXCEL_LOCK:
        pythoncom.CoInitialize()
        excel = None
        wb = None
        try:
            excel = win32com.client.DispatchEx("Excel.Application")
            excel.Visible = False
            excel.DisplayAlerts = False
            wb = excel.Workbooks.Open(out_path)
            sh = wb.Sheets("报销附表")

            # 1. Claimant Name in T1 (Merged T1:U1)
            sh.Cells(1, 20).Value = preview["claimant_name"] or ""

            # Optional header rename if user asked to rename 汽车 -> 出租车
            if preview["bus_header"] == "出租车":
                sh.Cells(2, 9).Value = "出租车"

            # 2. Expand data rows if unique dates > 4
            num_days = len(rows)
            slot_count = max(4, num_days)
            extra_rows = slot_count - 4
            if extra_rows > 0:
                for _ in range(extra_rows):
                    sh.Rows(5).Copy()
                    sh.Rows(7).Insert()
                excel.CutCopyMode = False

            # 3. Clear & fill data rows 4 .. (3 + slot_count)
            for slot_idx in range(slot_count):
                r = 4 + slot_idx
                sh.Rows(r).RowHeight = 24.0
                for c in range(1, 21):
                    sh.Cells(r, c).Value = None
                sh.Cells(r, 21).Formula = f"=C{r}+F{r}+I{r}+K{r}+M{r}+N{r}+O{r}+P{r}+Q{r}+S{r}"

                if slot_idx < num_days:
                    rd = rows[slot_idx]
                    sh.Cells(r, 1).NumberFormatLocal = "@"
                    sh.Cells(r, 1).Value = rd["date"]
                    sh.Cells(r, 2).Value = rd["weekday"]

                    _write_amt_cell(sh, r, 3, rd["flight_amt"])
                    if rd["flight_route"]:
                        sh.Cells(r, 4).Value = rd["flight_route"]
                    if rd["flight_count"]:
                        sh.Cells(r, 5).Value = rd["flight_count"]

                    _write_amt_cell(sh, r, 6, rd["train_amt"])
                    if rd["train_route"]:
                        sh.Cells(r, 7).Value = rd["train_route"]
                    if rd["train_count"]:
                        sh.Cells(r, 8).Value = rd["train_count"]

                    _write_amt_cell(sh, r, 9, rd["bus_amt"])
                    if rd["bus_route"]:
                        sh.Cells(r, 10).Value = rd["bus_route"]

                    _write_amt_cell(sh, r, 11, rd["didi_amt"])
                    if rd["didi_route"]:
                        sh.Cells(r, 12).Value = rd["didi_route"]

                    _write_amt_cell(sh, r, 13, rd["city_amt"])
                    _write_amt_cell(sh, r, 14, rd["hotel_amt"])
                    _write_amt_cell(sh, r, 15, rd["meal_amt"])
                    _write_amt_cell(sh, r, 16, rd["stipend_amt"])

                    _write_amt_cell(sh, r, 17, rd["hosp_amt"])
                    if rd["hosp_note"]:
                        sh.Cells(r, 18).Value = rd["hosp_note"]

                    _write_amt_cell(sh, r, 19, rd["other_amt"])
                    if rd["other_note"]:
                        sh.Cells(r, 20).Value = rd["other_note"]

            # 4. Refresh Total Row formulas
            total_r = 4 + slot_count
            last_data_r = total_r - 1
            for col_idx, col_let in [
                (3, "C"), (6, "F"), (9, "I"), (11, "K"),
                (13, "M"), (14, "N"), (15, "O"), (16, "P"),
                (17, "Q"), (19, "S"), (21, "U")
            ]:
                sh.Cells(total_r, col_idx).Formula = f"=SUM({col_let}4:{col_let}{last_data_r})"

            # 5. Clean template placeholder '例如：2026.10.5借2000元' & write actual cash advances
            adv_title_r = 11 + extra_rows
            advances = [str(a).strip() for a in (preview["cash_advances"] or []) if str(a).strip()]
            # If more than 6 advances, insert additional merged rows
            if len(advances) > 6:
                for _ in range(len(advances) - 6):
                    sh.Rows(adv_title_r + 2).Copy()
                    sh.Rows(adv_title_r + 5).Insert()
                excel.CutCopyMode = False

            max_adv_slots = max(6, len(advances))
            for idx in range(max_adv_slots):
                ar = adv_title_r + 1 + idx
                sh.Cells(ar, 1).Value = advances[idx] if idx < len(advances) else None

            wb.Save()
            wb.Close(SaveChanges=True)
            wb = None
        finally:
            if wb is not None:
                try:
                    wb.Close(SaveChanges=False)
                except Exception:
                    pass
            if excel is not None:
                try:
                    excel.Quit()
                except Exception:
                    pass
            pythoncom.CoUninitialize()

    return out_path
