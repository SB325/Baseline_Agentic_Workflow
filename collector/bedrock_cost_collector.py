#!/usr/bin/env python3
"""
Bedrock cost / token collector for Agentic Baseline.

Polls AWS Cost Explorer (spend in USD) and CloudWatch (token counts,
invocations) and emits OpenTelemetry metrics to the OTel collector at
OTEL_EXPORTER_OTLP_ENDPOINT (default http://otelcol:4317).

Designed to run as a sidecar container in Agentic_Baseline/docker-compose.yml
on the same `homeserver` network as otelcol.
"""
import os
import time

import boto3
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.metrics import set_meter_provider

OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otelcol:4317")
REGION = os.getenv("AWS_REGION", "us-east-1")
INTERVAL = int(os.getenv("COLLECTOR_INTERVAL_SECONDS", "300"))
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-sonnet-20240229-v1:0")


def setup_metrics():
    exporter = OTLPMetricExporter(endpoint=OTLP_ENDPOINT, insecure=True, timeout=10000)
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=10000)
    provider = MeterProvider(metric_readers=[reader])
    set_meter_provider(provider)
    return metrics.get_meter("bedrock-cost-collector")


def collect_cost_usd(ce_client):
    """Return today-to-date unblended cost for Amazon Bedrock."""
    today = time.strftime("%Y-%m-01")
    result = ce_client.get_cost_and_usage(
        TimePeriod={"Start": today, "End": time.strftime("%Y-%m-%d")},
        Granularity="DAILY",
        Metrics=["UnblendedCost", "UsageQuantity"],
        Filter={
            "Dimensions": {
                "Key": "SERVICE",
                "Values": ["Amazon Bedrock"]
            }
        },
    )
    total_usd = 0.0
    for period in result.get("ResultsByTime", []):
        amount = period.get("Total", {}).get("UnblendedCost", {}).get("Amount", 0)
        total_usd += float(amount)
    return total_usd


def collect_cloudwatch(cw_client, metric_name):
    """Return the latest Sum datapoint for a Bedrock CloudWatch metric."""
    stats = cw_client.get_metric_statistics(
        Namespace="AWS/Bedrock",
        MetricName=metric_name,
        Dimensions=[
            {"Name": "ModelID", "Value": MODEL_ID},
            {"Name": "Region", "Value": REGION},
        ],
        StartTime=time.time() - 600,
        EndTime=time.time(),
        Period=300,
        Statistics=["Sum"],
    )
    datapoints = stats.get("Datapoints", [])
    if not datapoints:
        return 0
    latest = max(datapoints, key=lambda d: d["Timestamp"])
    return float(latest.get("Sum", 0))


def main():
    meter = setup_metrics()

    cost_gauge = meter.create_gauge(
        name="aws.bedrock.cost_usd",
        description="Daily Bedrock spend in USD",
        unit="USD",
    )
    input_tokens_gauge = meter.create_gauge(
        name="aws.bedrock.input_tokens",
        description="Bedrock input token count",
        unit="tokens",
    )
    output_tokens_gauge = meter.create_gauge(
        name="aws.bedrock.output_tokens",
        description="Bedrock output token count",
        unit="tokens",
    )
    invocations_gauge = meter.create_gauge(
        name="aws.bedrock.invocations",
        description="Bedrock invocation count",
        unit="1",
    )

    common_attrs = {"region": REGION, "provider": "bedrock", "model": MODEL_ID}

    ce = boto3.client("ce", region_name=REGION)
    cw = boto3.client("cloudwatch", region_name=REGION)

    while True:
        try:
            cost_usd = collect_cost_usd(ce)
            cost_gauge.set(cost_usd, attributes=common_attrs)

            input_tokens = collect_cloudwatch(cw, "InputTokenCount")
            input_tokens_gauge.set(input_tokens, attributes=common_attrs)

            output_tokens = collect_cloudwatch(cw, "OutputTokenCount")
            output_tokens_gauge.set(output_tokens, attributes=common_attrs)

            invocations = collect_cloudwatch(cw, "Invocations")
            invocations_gauge.set(invocations, attributes=common_attrs)

        except Exception as exc:  # noqa: BLE001
            print(f"Collection error: {exc}")

        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()