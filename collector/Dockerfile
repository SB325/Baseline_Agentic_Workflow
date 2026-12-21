FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bedrock_cost_collector.py .

ENV OTEL_EXPORTER_OTLP_ENDPOINT=http://otelcol:4317
ENV AWS_REGION=us-east-1
ENV COLLECTOR_INTERVAL_SECONDS=300
ENV BEDROCK_MODEL_ID=anthropic.claude-3-sonnet-20240229-v1:0

CMD ["python", "bedrock_cost_collector.py"]