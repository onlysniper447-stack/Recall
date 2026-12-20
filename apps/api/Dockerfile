FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY recall_api ./recall_api
ENV RECALL_DATABASE_URL=sqlite:////data/recall.db
EXPOSE 8000
CMD ["uvicorn", "recall_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
