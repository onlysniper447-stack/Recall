FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY alembic.ini ./
COPY migrations ./migrations
COPY recall_api ./recall_api
EXPOSE 8000
# Run migrations separately (`alembic upgrade head`) before starting the API.
CMD ["uvicorn", "recall_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
