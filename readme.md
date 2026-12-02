# METEOR 机器翻译质量评估平台

## 本地运行（VS Code 终端）
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py        # 打开 http://127.0.0.1:5000
```
首次启动会自动下载 NLTK 的 WordNet 数据，需要联网。

## 接口
- `GET  /health` 健康检查
- `POST /api/evaluate` JSON：`{"lang":"en","hypotheses":[...],"references":[...]}`
- `POST /api/evaluate_file` 表单上传 `file`（CSV）与 `lang`

## 生产部署
`gunicorn app:app`，或使用 Dockerfile 构建镜像。