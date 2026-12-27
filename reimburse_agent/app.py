import os
import uuid
from flask import Flask, jsonify, request, send_file, send_from_directory

from .config import BASE_DIR, load_settings, save_settings, test_llm_connection
from .agent_core import ReimburseAgent, SAMPLE_629_DIR
from .excel_exporter import export_to_xls

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
EXPORT_DIR = os.path.join(BASE_DIR, "导出报销表")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EXPORT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_DIR)
agent = ReimburseAgent()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/state", methods=["GET"])
def get_state():
    cfg = load_settings()
    conn = test_llm_connection(cfg)
    payload = agent.get_full_payload()
    payload["engine_status"] = conn
    return jsonify(payload)


@app.route("/api/reset", methods=["POST"])
def reset_state():
    payload = agent.reset_workspace()
    payload["engine_status"] = test_llm_connection(load_settings())
    return jsonify(payload)


@app.route("/api/chat", methods=["POST"])
def chat_and_upload():
    message = ""
    saved_paths = []
    batch_dir = os.path.join(UPLOAD_DIR, uuid.uuid4().hex[:10])

    if request.content_type and "multipart/form-data" in request.content_type:
        message = request.form.get("message", "")
        files = request.files.getlist("files")
        if files:
            os.makedirs(batch_dir, exist_ok=True)
            for f in files:
                if not f or not f.filename:
                    continue
                clean_name = os.path.basename(f.filename)
                ext = os.path.splitext(clean_name)[1].lower()
                if ext in (".xls", ".xlsx"):
                    # Skip template/excel spreadsheets if user drags an entire folder
                    continue
                dest = os.path.join(batch_dir, clean_name)
                if os.path.exists(dest):
                    stem, ext_s = os.path.splitext(clean_name)
                    dest = os.path.join(batch_dir, f"{stem}_{uuid.uuid4().hex[:4]}{ext_s}")
                f.save(dest)
                saved_paths.append(dest)
    else:
        data = request.get_json(silent=True) or {}
        message = data.get("message", "")

    extract_dir = os.path.join(batch_dir, "unzipped")
    payload = agent.handle_chat_turn(message, saved_paths, extract_dir)
    payload["engine_status"] = test_llm_connection(load_settings())
    return jsonify(payload)


@app.route("/api/load-sample", methods=["POST"])
def load_sample_629():
    if not os.path.exists(SAMPLE_629_DIR):
        return jsonify({"error": f"未找到示例目录: {SAMPLE_629_DIR}"}), 404
    sample_files = []
    for name in sorted(os.listdir(SAMPLE_629_DIR)):
        ext = os.path.splitext(name)[1].lower()
        if ext in (".pdf", ".png", ".jpg", ".jpeg", ".zip"):
            sample_files.append(os.path.join(SAMPLE_629_DIR, name))
    batch_dir = os.path.join(UPLOAD_DIR, f"sample_{uuid.uuid4().hex[:8]}")
    payload = agent.handle_chat_turn(
        "请帮我识别并填充 6.29-7.2 文件夹里的所有差旅消费记录",
        sample_files,
        os.path.join(batch_dir, "unzipped"),
    )
    payload["engine_status"] = test_llm_connection(load_settings())
    return jsonify(payload)


@app.route("/api/expense", methods=["POST"])
def add_expense():
    data = request.get_json(force=True)
    agent.add_manual_expense(data)
    return jsonify(agent.get_full_payload())


@app.route("/api/expense/<item_id>", methods=["PUT", "DELETE"])
def modify_expense(item_id: str):
    if request.method == "DELETE":
        agent.delete_expense(item_id)
    else:
        data = request.get_json(force=True)
        agent.update_single_expense(item_id, data)
    return jsonify(agent.get_full_payload())


@app.route("/api/meta", methods=["PUT"])
def update_meta():
    data = request.get_json(force=True)
    agent.update_meta(data)
    return jsonify(agent.get_full_payload())


@app.route("/api/settings", methods=["GET", "POST"])
def handle_settings():
    if request.method == "GET":
        cfg = load_settings()
        return jsonify({
            "provider": cfg.get("provider"),
            "base_url": cfg.get("base_url"),
            "api_key": cfg.get("api_key"),
            "model": cfg.get("model"),
            "default_year": cfg.get("default_year", 2026),
            "status": test_llm_connection(cfg),
        })
    data = request.get_json(force=True)
    updates = {}
    for k in ("provider", "base_url", "model", "default_year"):
        if k in data:
            updates[k] = data[k]
    if "api_key" in data and data["api_key"] is not None:
        # Only overwrite if user typed a non-masked key or explicitly cleared it
        raw_k = str(data["api_key"]).strip()
        if "..." not in raw_k:
            updates["api_key"] = raw_k
    cfg = save_settings(updates)
    status = test_llm_connection(cfg)
    payload = agent.get_full_payload()
    payload["engine_status"] = status
    return jsonify({"status": status, "payload": payload})


@app.route("/api/settings/test", methods=["POST"])
def test_settings():
    data = request.get_json(force=True)
    cfg = load_settings()
    for k in ("provider", "base_url", "model"):
        if k in data and data[k] is not None:
            cfg[k] = data[k]
    if "api_key" in data and data["api_key"] is not None:
        raw_k = str(data["api_key"]).strip()
        if "..." not in raw_k:
            cfg["api_key"] = raw_k
    return jsonify(test_llm_connection(cfg))


@app.route("/api/export", methods=["POST"])
def export_excel():
    try:
        out_path = export_to_xls(agent.state["expenses"], agent.state["meta"], EXPORT_DIR)
        return send_file(
            out_path,
            as_attachment=True,
            download_name=os.path.basename(out_path),
            mimetype="application/vnd.ms-excel",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def main():
    port = int(os.environ.get("PORT", 5008))
    print(f"\n=======================================================")
    print(f"  差旅报销填表智能体 (Reimburse Agent) 已启动！")
    print(f"  浏览器访问地址: http://127.0.0.1:{port}")
    print(f"  导出的 Excel 将同时保存在: {EXPORT_DIR}")
    print(f"=======================================================\n")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
