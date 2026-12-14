FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY demand_forecasting ./demand_forecasting
ENV DF_DATA_PATH=/app/data/daily_demand.csv \
    DF_MODEL_DIR=/app/artifacts/model
EXPOSE 8000
CMD ["uvicorn", "demand_forecasting.api:app", "--host", "0.0.0.0", "--port", "8000"]
