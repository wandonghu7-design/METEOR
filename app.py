"""Flask 应用：METEOR 机器翻译质量评估平台。

本地运行：  python app.py
线上运行：  gunicorn app:app
"""
import csv
import io
import os

from flask import Flask, jsonify, render_template, request

from evaluator import SUPPORTED_LANGS, ensure_nltk_data, evaluate_batch

MAX_ITEMS = 5000  # 单次最多评估的句子数

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 上传文件上限 5 MB

ensure_nltk_data()


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def _normalize_refs(value) -> list[str]:
    """把一条参考译文（字符串或字符串列表）统一成列表。"""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    return []


@app.get("/")
def index():
    return render_template("index.html", langs=SUPPORTED_LANGS)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/evaluate")
def api_evaluate():
    """JSON 接口。

    请求体示例：
    {
      "lang": "en",
      "hypotheses": ["the cat sits on the mat"],
      "references": ["the cat is on the mat"]        // 每项可为字符串或字符串列表
    }
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _error("请求体必须是 JSON 对象")

    hyps = data.get("hypotheses")
    refs = data.get("references")
    if not isinstance(hyps, list) or not isinstance(refs, list):
        return _error("hypotheses 和 references 必须是列表")
    if len(hyps) > MAX_ITEMS:
        return _error(f"单次最多评估 {MAX_ITEMS} 句")

    try:
        result = evaluate_batch(
            [str(h) for h in hyps],
            [_normalize_refs(r) for r in refs],
            data.get("lang", "en"),
        )
    except ValueError as e:
        return _error(str(e))
    return jsonify(result)


@app.post("/api/evaluate_file")
def api_evaluate_file():
    """CSV 上传接口。

    CSV 需要 UTF-8 编码，表头包含 hypothesis，以及一个或多个以 reference 开头的列
    （如 reference、reference_2），多个参考译文取得分最高者。
    """
    file = request.files.get("file")
    if file is None or not file.filename:
        return _error("请选择要上传的 CSV 文件")

    try:
        text = file.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        return _error("文件编码必须是 UTF-8")

    reader = csv.DictReader(io.StringIO(text))
    fields = reader.fieldnames or []
    ref_cols = [c for c in fields if c.strip().lower().startswith("reference")]
    if "hypothesis" not in [c.strip().lower() for c in fields] or not ref_cols:
        return _error("CSV 表头必须包含 hypothesis 列和至少一个 reference 列")

    hyp_col = next(c for c in fields if c.strip().lower() == "hypothesis")
    hyps, refs = [], []
    for row in reader:
        hyps.append(row.get(hyp_col) or "")
        refs.append([row.get(c) or "" for c in ref_cols])
        if len(hyps) > MAX_ITEMS:
            return _error(f"单次最多评估 {MAX_ITEMS} 句")

    try:
        result = evaluate_batch(hyps, refs, request.form.get("lang", "en"))
    except ValueError as e:
        return _error(str(e))
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)