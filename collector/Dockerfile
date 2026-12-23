FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bedrock_cost_collector.py .

ENV OTEL_EXPORTER_OTLP_ENDPOINT=http://otelcol:4317
ENV AWS_REGION=us-east-1
ENV COLLECTOR_INTERVAL_SECONDS=300
ARG BEDROCK_MODEL_ID
ENV BEDROCK_MODEL_ID=${BEDROCK_MODEL_ID}

CMD ["python", "bedrock_cost_collector.py"]