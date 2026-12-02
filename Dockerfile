FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && python -m nltk.downloader wordnet omw-1.4
COPY . .
ENV PORT=8000
EXPOSE 8000
CMD gunicorn -w 2 -b 0.0.0.0:${PORT} --timeout 120 app:app