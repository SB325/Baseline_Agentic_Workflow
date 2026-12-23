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
from datetime import datetime, timedelta, timezone
from opentelemetry.sdk.resources import Resource

OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otelcol:4317")
REGION = os.getenv("AWS_REGION", "us-east-1")
INTERVAL = int(os.getenv("COLLECTOR_INTERVAL_SECONDS", "600"))
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "nvidia.nemotron-nano-12b-v2")

resource = Resource.create({
    "service.name": "bedrock-cost-collector",
    "service.instance.id": "bedrock-cost-collector-01",  # fixed, not hostname/pod
    "region": REGION,
})

def setup_metrics():
    try:
        exporter = OTLPMetricExporter(endpoint=OTLP_ENDPOINT, insecure=True, timeout=10000)
        reader = PeriodicExportingMetricReader(exporter, export_interval_millis=10000)
        provider = MeterProvider(resource=resource, metric_readers=[reader])
        set_meter_provider(provider)
        return metrics.get_meter("bedrock-cost-collector")
    except Exception as e:
        print(f"Error:\n{e}")


def collect_cost_usd(ce_client, cost_gauge, common_attrs):
    try:
        """Return today-to-date unblended cost for Amazon Bedrock."""
        today = time.strftime("%Y-%m-01")
        result = ce_client.get_cost_and_usage(
            TimePeriod={"Start": today, "End": time.strftime("%Y-%m-%d")},
            Granularity="DAILY",
            Metrics=["UnblendedCost"], #, "UsageQuantity"],
            GroupBy=[{"Type": "DIMENSION", "Key": "SERVICE"}],
        )
        total_usd = 0.0
        print('Datapoints collected.')
        for period in result.get("ResultsByTime", []):
            for group in period.get("Groups", []):
                service_name = group["Keys"][0]
                amount = group.get("Metrics", {}).get("UnblendedCost", {}).get("Amount", 0)
                total_usd += float(amount)
                cost_gauge.set(
                    float(amount),
                    attributes={**common_attrs, "service": service_name}
                )
        print(f"AWS Cost Explorer Balance: ${total_usd}")
        return total_usd
    except Exception as e:
        print(f"Error:\n{e}")

def collect_cloudwatch(cw_client, metric_name):
    try:
        """Return the latest Sum datapoint for a Bedrock CloudWatch metric."""
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(seconds=INTERVAL)
        # if metric_name == "Invocations":
        stats = cw_client.get_metric_statistics(
            Namespace="AWS/Bedrock",
            MetricName=metric_name,
            Dimensions=[
                {"Name": "ModelId", "Value": MODEL_ID},
            ],
            StartTime=start_time,
            EndTime=end_time,
            Period=60,
            Statistics=["Sum"],
        )
        # else:
        #     stats = cw_client.get_metric_statistics(
        #         Namespace="AWS/Bedrock",
        #         MetricName=metric_name,
        #         Dimensions=[
        #             {"Name": "ModelId", "Value": MODEL_ID},
        #         ],
        #         StartTime=start_time,
        #         EndTime=end_time,
        #         Period=60,
        #         ExtendedStatistics=["p95"],
        #     )
        datapoints = stats.get("Datapoints", [])
        if not datapoints:
            print(f'no datapoints collected for ModelID {MODEL_ID} and region {REGION}')
            return 0
        print('Datapoints collected.')
        latest = max(datapoints, key=lambda d: d["Timestamp"])
        print(f'Latest: {latest}')
        # if metric_name == "Invocations":
        return float(latest.get("Sum", None))
        # else:
        #     return float(latest.get("ExtendedStatistics", {}).get("p95", None))
    
    except Exception as e:
        print(f"Error:\n{e}")

def main():
    try:
        meter = setup_metrics()

        cost_gauge = meter.create_gauge(
            name="aws.bedrock.cost_usd",
            description="Daily Bedrock spend in USD",
            unit="USD",
        )

        cost_gauge_by_service = meter.create_gauge(
            name="aws.bedrock.cost_usd_group",
            description="Daily Bedrock spend by group in USD",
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
                cost_usd = collect_cost_usd(ce, cost_gauge_by_service, common_attrs)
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
    except Exception as e:
        print(f"Error:\n{e}")

if __name__ == "__main__":
    main()