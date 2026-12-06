"""Simulated industrial IoT sensor telemetry publisher over MQTT.

Usage:
    python -m scripts.mqtt_simulator [--host HOST] [--port PORT] [--interval SEC] [--count N]
"""

from __future__ import annotations

import argparse
import json
import random
import time

import paho.mqtt.client as mqtt

from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging

logger = get_logger(__name__)

SAMPLE_FLEET = [
    ("M14860", "L"),
    ("M14861", "M"),
    ("M14862", "H"),
    ("M14863", "L"),
]


def build_telemetry_payload(
    machine_id: str, machine_type: str, rng: random.Random
) -> dict[str, object]:
    """Generate a realistic AI4I-bounded sensor payload."""
    is_stressed = rng.random() < 0.18
    return {
        "machine_id": machine_id,
        "Type": machine_type,
        "Air temperature [K]": round(rng.uniform(297.0, 303.5), 1),
        "Process temperature [K]": round(rng.uniform(308.0, 313.0), 1),
        "Rotational speed [rpm]": int(
            rng.uniform(1220, 1380) if is_stressed else rng.uniform(1400, 1900)
        ),
        "Torque [Nm]": round(
            rng.uniform(55.0, 72.0) if is_stressed else rng.uniform(28.0, 48.0), 1
        ),
        "Tool wear [min]": int(rng.uniform(180, 240) if is_stressed else rng.uniform(10, 150)),
    }


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Publish simulated sensor telemetry over MQTT.")
    parser.add_argument("--host", default=settings.mqtt_broker_host, help="MQTT broker host.")
    parser.add_argument(
        "--port", type=int, default=settings.mqtt_broker_port, help="MQTT broker port."
    )
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between publishes.")
    parser.add_argument("--count", type=int, default=0, help="Messages to publish (0 = infinite).")
    args = parser.parse_args(argv)

    setup_logging(settings.log_level, force=True)
    rng = random.Random(settings.random_seed)

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id="sentinelpm-mqtt-simulator",
    )
    client.connect(args.host, args.port, keepalive=60)
    client.loop_start()

    sent = 0
    try:
        while args.count == 0 or sent < args.count:
            machine_id, mtype = SAMPLE_FLEET[sent % len(SAMPLE_FLEET)]
            topic = f"sentinelpm/sensors/{machine_id}/telemetry"
            payload = build_telemetry_payload(machine_id, mtype, rng)
            client.publish(topic, json.dumps(payload), qos=1)
            sent += 1
            logger.info("Published telemetry #%d to %s", sent, topic)
            if args.count == 0 or sent < args.count:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        logger.info("MQTT simulator stopped.")
    finally:
        client.loop_stop()
        client.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
