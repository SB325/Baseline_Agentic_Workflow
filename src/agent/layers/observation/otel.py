from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor
SystemMetricsInstrumentor().instrument() # Automatically collects CPU, memory, etc.

import time
import os, sys   
import pdb
import subprocess
# Traces
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
# from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
# Metrics
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    MetricExportResult,
    PeriodicExportingMetricReader,
)
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter # For OTLP/gRPC
# Logs
import logging
from opentelemetry._logs import set_logger_provider
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.metrics import Observation, CallbackOptions
from dotenv import load_dotenv
from enum import Enum
from uuid import uuid4
import functools
import asyncio
# import inspect

load_dotenv(override=True) 
in_docker = os.getenv("INDOCKER")
# service_name = os.getenv("OTEL_SERVICE_NAME")
otelcol_service_name = os.getenv("OTEL_SERVICE_NAME")
otel_service_port = os.getenv("OTEL_SERVICE_PORT")

def get_otel_ip():

    # Run a command and capture its stdout and stderr
    if in_docker:
        ip = f"{otelcol_service_name}"
    else:
        ip = subprocess.run(
            [
                "docker",
                "inspect",
                "-f",
                "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                otelcol_service_name,
            ],
            capture_output=True,  # Capture stdout and stderr
            text=True,           # Decode output as text (UTF-8 by default)
            check=True           # Raise CalledProcessError if the command returns a non-zero exit code
        ).stdout.strip() #('\n', '')
    return f'{ip}:{otel_service_port}'

class otel_tracer():
    def __init__(self, service_name: str = 'default'):
        self.service_name = service_name
        # Configure the service name and other resource attributes
        self.resourceAttributes = Resource(attributes={
            "service.name": self.service_name,
        })
        try:
            # Set the global tracer provider
            provider = TracerProvider(resource=self.resourceAttributes)
            # Configure the OTLP exporter
            otlp_exporter = OTLPSpanExporter(endpoint=f"{get_otel_ip()}", insecure=True)
            # Add a span processor to the provider
            provider.add_span_processor(SimpleSpanProcessor(otlp_exporter))
            trace.set_tracer_provider(provider)
            # Store provider reference for direct flush (bypasses global provider reset)
            self.provider = provider
            # Acquire a tracer for use in your application
            self.tracer = trace.get_tracer(__name__)
        except Exception as e:
            logs = otel_logger()
            logs.error(e)
            
    def set_span(self, span_name: str):
        print(f"Tracing span: {span_name}.")
        return self.tracer.start_as_current_span(span_name)

# ===============================
class meterType(Enum):
    counter = "AsynchronousCounter"
    upDownCounter = "AsynchronousUpDownCounter"
    gauge = "ObservableGauge"
    histogram = "Histogram"

# https://opentelemetry-python.readthedocs.io/en/latest/sdk/metrics.export.html#
# 1. Configure the MeterProvider with a Console Exporter (not necessary)
# The MetricExporter prints metrics to the console for demonstration purposes.
metric_reader = PeriodicExportingMetricReader(
        exporter=OTLPMetricExporter(endpoint=f"{get_otel_ip()}", insecure=True, timeout=30000),
        export_interval_millis=10000)
meter_provider = MeterProvider(metric_readers=[metric_reader])

# Sets the global default meter provider
metrics.set_meter_provider(meter_provider)
class otel_metrics():
    def __init__(self, meter_prefix: str = 'default'):
        self.meter_prefix = meter_prefix
        # pdb.set_trace()
    
    def callback_passthrough(self, options: CallbackOptions, funct):
        val_out = asyncio.run(funct())
        yield Observation(val_out)  

    def create_meter(self, 
            meter_name : str, 
            meter_type: meterType,
            description: str,
            callback_function_int = None, # function returning int or float
        ):
        self.meter_objects = {
            'counters': [], 
            'upDownCounters': [], 
            'observableGauges': [],
            'histograms': [],
        }
        try:
            meter_name = self.meter_prefix +  '.' + meter_name
            # pdb.set_trace()
            callback = functools.partial(self.callback_passthrough, funct=callback_function_int)
            # callbacks = self.callback_passthrough(options=, funct=callback_function_int) if callback_function_int else None
            callback = [callback] if callback_function_int else None
            # 2. Acquire a meter
            # A meter is associated with a specific name (e.g., application/library name) and version.
            meter = metrics.get_meter(name=meter_name, version="1.39.1")
        except Exception as e:
            logs = otel_logger()
            logs.error(f"Failed to acquire a Meter.\n{e}")

        try:
            meterType(meter_type)
        except Exception as e:
            logs = otel_logger()
            logs.error(f"Invalid Meter Name: {meter_type}\n{e}")

        try:
            if meter_type == meterType.counter.value:
                # 3. Create a synchronous instrument (Counter)
                # Counters are used for values that only increase, like the number of requests or errors.
                self.meter_objects['counters'].append(
                    meter.create_counter(
                        meter_name,  # ex: "http.server.requests.total",
                        unit="1",
                        description=description,
                    )
                )
            if meter_type == meterType.upDownCounter.value:
                self.meter_objects['upDownCounters'].append(
                    meter.create_up_down_counter(
                        meter_name,  # ex: "http.server.requests.total",
                        unit="1",
                        description=description,
                    )
                )
                
            if meter_type == meterType.gauge.value:
                self.meter_objects['observableGauges'].append(
                    meter.create_observable_gauge(
                        name=meter_name,  # ex: "http.server.requests.total",
                        callbacks=callback,
                        unit="1",
                        description=description,
                    )
                )

            if meter_type == meterType.histogram.value:
                self.meter_objects['histograms'].append(
                    meter.create_histogram(
                        meter_name,  # ex: "http.server.requests.total",
                        unit="1",
                        description=description,
                    )
                )
        except Exception as e:
            logs = otel_logger()
            logs.error(e)

    def update_counter(self, counter_name, increase_by: int = 1, attributes: dict = None):
        try:
            counter = [val for val in self.meter_objects['counters']
                    if counter_name in val.name]
            if not counter:
                print(f"Counter name {counter_name} not found.")

            counter[0].add(increase_by, attributes)
        except Exception as e:
            logs = otel_logger()
            logs.error(e)

    def update_up_down_counter(self, counter_name, change_by: int = 1, attributes: dict = None):
        try:
            upDownCounter = {val.name:val for val in self.meter_objects['upDownCounters']
                if counter_name in val.name}

            if not upDownCounter:
                print(f"UpDownCounter name {counter_name} not found.")
            
            upDownCounter[counter_name].add(change_by, attributes)
        except Exception as e:
            logs = otel_logger()
            logs.error(e)

    # def update_gauge(self):
    #     try:
    #         gauge = [val for val in self.meter_objects['observableGauges']
    #                 if counter_name in val.name]
        
    #         if not gauge:
    #             print(f"Gauge name {counter_name} not found.")
    #     except Exception as e:
    #         logs = otel_logger()
    #         logs.error(e)

    def update_histogram(self, counter_name, ammount: int, attributes: dict=None, context=None):
        try:
            histogram = [val for val in self.meter_objects['histograms']
                if counter_name in val.name]
        
            if not histogram:
                print(f"Histogram name {counter_name} not found.")
            
            histogram[0].record(ammount, attributes, context)
        except Exception as e:
            logs = otel_logger()
            logs.error(e)

# =======================================================================
class otel_logger():
    def __init__(self, instance_id: str = 'default'):
        self.instance_id = instance_id

        resource = Resource.create({ "service.instance.id": self.instance_id})
        # 2. Configure the Logger Provider
        logger_provider = LoggerProvider(resource=resource)
        set_logger_provider(logger_provider)
        # 3. Configure the exporter (e.g., OTLP to a collector running on localhost:4317)
        # Use insecure=True if your collector does not have TLS configured
        log_exporter = OTLPLogExporter(endpoint=f"{get_otel_ip()}", insecure=True)
        # 4. Add a processor to the provider
        logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
        # 5. Attach OTLP handler to the Python standard logging
        handler = LoggingHandler(level=logging.DEBUG, logger_provider=logger_provider)
        logging.getLogger().setLevel(logging.DEBUG) # Ensure all levels are captured
        logging.getLogger().addHandler(handler)
        # 6. Use standard Python logging
        self.logger = logging.getLogger(__name__)

    def info(self, msg):
        self.logger.info(msg)

    def debug(self, msg):
        self.logger.debug(msg)

    def warning(self, msg):
        self.logger.warning(msg)
    
    def error(self, msg):
        frame = sys._getframe(1)
        func_name = frame.f_code.co_name
        filename = frame.f_code.co_filename
        lineno = frame.f_lineno
        new_msg = f"Error at function {func_name} in {filename}:{lineno}\n{msg}"
        self.logger.error(new_msg)

    def critical(self, msg):
        self.logger.critical(msg, exc_info=True)
    
    def exception(self, msg):
        frame = sys._getframe(1)
        func_name = frame.f_code.co_name
        filename = frame.f_code.co_filename
        lineno = frame.f_lineno
        new_msg = f"Exception at function {func_name} in {filename}:{lineno}\n{msg}"
        self.logger.error(new_msg)

if __name__ == "__main__":
    metric = otel_metrics()
    traces = otel_tracer()
    logs = otel_logger()

    metric.create_meter(
            meter_name = 'newmeter.test', 
            meter_type = "AsynchronousCounter",
            description = "Test async counter meter"
        )
    
    for i in range(5):
        metric.update_counter(
                counter_name = 'newmeter.test', 
                attributes = {'attribute': 1234})

    with traces.set_span(span_name = "First Span"):
        logs.info(f'My First Span')
        with traces.set_span(span_name = "Second Span"):
            logs.info(f'My Second Span')
    
    print('done')


class OTelObservation:
    """Combined observation wrapper implementing IObservation protocol."""

    def __init__(self, service_name: str = 'default'):
        self.tracer = otel_tracer(service_name=service_name)
        self.metrics = otel_metrics(meter_prefix=service_name)
        self.logger = otel_logger(instance_id=service_name)

    def trace(self, name: str):
        return self.tracer.set_span(name)

    def metric(self, name: str):
        return self.metrics

    def log(self, level: str, msg: str):
        getattr(self.logger, level, self.logger.info)(msg)

    def flush(self, timeout_millis: int = 5000):
        """Force-export all buffered spans and shutdown the tracer provider."""
        if hasattr(self.tracer, 'provider') and self.tracer.provider is not None:
            self.tracer.provider.force_flush(timeout_millis=timeout_millis)
            self.tracer.provider.shutdown()
        else:
            print("DEBUG flush: no provider found")
