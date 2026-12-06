"""HTTP client for communicating with the SentinelPM FastAPI backend."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import httpx

from app.core.exceptions import ApiClientError

logger = logging.getLogger(__name__)


class ApiClient:
    """Resilient HTTP client for FastAPI REST endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
        token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport
        self._custom_client = client
        self.token = token

    def _headers(self) -> dict[str, str]:
        if self.token:
            return {"Authorization": f"Bearer {self.token}"}
        return {}

    @contextmanager
    def _client(self, timeout: float | None = None) -> Generator[httpx.Client, None, None]:
        if self._custom_client is not None:
            yield self._custom_client
        else:
            with httpx.Client(
                timeout=timeout or self.timeout,
                transport=self.transport,
                headers=self._headers(),
            ) as c:
                yield c

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def is_available(self) -> bool:
        """Quickly check if the API server is reachable."""
        try:
            with self._client(timeout=2.0) as client:
                resp = client.get(self._url("/health"))
                return resp.status_code == 200
        except Exception:
            return False

    def login(self, username: str, password: str) -> dict[str, Any]:
        """Authenticate against /auth/token and store the returned Bearer token."""
        try:
            with self._client() as client:
                resp = client.post(
                    self._url("/auth/token"),
                    json={"username": username, "password": password},
                )
                resp.raise_for_status()
                data = resp.json()
                self.token = data.get("access_token")
                return data
        except httpx.HTTPStatusError as exc:
            msg = f"Login failed ({exc.response.status_code}): {exc.response.text}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Login request error: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def check_health(self) -> dict[str, Any]:
        """Fetch API service health probe."""
        try:
            with self._client() as client:
                resp = client.get(self._url("/health"))
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            msg = f"API health check failed with status {exc.response.status_code}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Cannot connect to API at {self.base_url}: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def check_readiness(self) -> dict[str, Any]:
        """Fetch API model readiness probe."""
        try:
            with self._client() as client:
                resp = client.get(self._url("/ready"))
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            msg = f"API readiness check failed with status {exc.response.status_code}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Cannot reach readiness probe at {self.base_url}: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def get_model_info(self) -> dict[str, Any]:
        """Fetch model metadata, thresholds and feature specifications."""
        try:
            with self._client() as client:
                resp = client.get(self._url("/model/info"), headers=self._headers())
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            msg = f"Failed to retrieve model info: {exc.response.text}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"API connection error retrieving model info: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def predict(self, record: dict[str, Any], *, machine_id: str | None = None) -> dict[str, Any]:
        """Submit a single sensor record for failure prediction."""
        params = {"machine_id": machine_id} if machine_id else None
        try:
            with self._client() as client:
                resp = client.post(
                    self._url("/predict"),
                    json=record,
                    params=params,
                    headers=self._headers(),
                )
                if resp.status_code == 422:
                    error_data = resp.json()
                    detail = error_data.get("error", {}).get("message", resp.text)
                    raise ApiClientError(f"Validation error: {detail}")
                resp.raise_for_status()
                return resp.json()
        except ApiClientError:
            raise
        except httpx.HTTPStatusError as exc:
            msg = f"Prediction failed with status {exc.response.status_code}: {exc.response.text}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Failed to connect to prediction endpoint: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def predict_batch(
        self, records: list[dict[str, Any]], *, machine_id: str | None = None
    ) -> dict[str, Any]:
        """Submit a batch of sensor records for failure prediction."""
        params = {"machine_id": machine_id} if machine_id else None
        try:
            with self._client(timeout=max(self.timeout, 30.0)) as client:
                resp = client.post(
                    self._url("/predict/batch"),
                    json={"records": records},
                    params=params,
                    headers=self._headers(),
                )
                if resp.status_code == 422:
                    error_data = resp.json()
                    detail = error_data.get("error", {}).get("message", resp.text)
                    raise ApiClientError(f"Batch validation error: {detail}")
                resp.raise_for_status()
                return resp.json()
        except ApiClientError:
            raise
        except httpx.HTTPStatusError as exc:
            msg = f"Batch prediction failed with status {exc.response.status_code}: {exc.response.text}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Failed to connect to batch prediction endpoint: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def explain(self, record: dict[str, Any], top_n: int = 3) -> dict[str, Any]:
        """Fetch SHAP explanation and narrative for a sensor record."""
        try:
            with self._client() as client:
                resp = client.post(
                    self._url("/explain"),
                    json={"record": record, "top_n": top_n},
                    headers=self._headers(),
                )
                if resp.status_code == 422:
                    error_data = resp.json()
                    detail = error_data.get("error", {}).get("message", resp.text)
                    raise ApiClientError(f"Explanation validation error: {detail}")
                resp.raise_for_status()
                return resp.json()
        except ApiClientError:
            raise
        except httpx.HTTPStatusError as exc:
            msg = f"Explanation failed with status {exc.response.status_code}: {exc.response.text}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Failed to connect to explain endpoint: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def get_monitoring_summary(self) -> dict[str, Any]:
        """Fetch real-time operational telemetry, latency, drift, and alerts."""
        try:
            with self._client() as client:
                resp = client.get(self._url("/monitoring/summary"), headers=self._headers())
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            msg = f"Monitoring summary request failed with status {exc.response.status_code}"
            logger.error(msg)
            raise ApiClientError(msg) from exc
        except Exception as exc:
            msg = f"Failed to connect to monitoring endpoint: {exc}"
            logger.error(msg)
            raise ApiClientError(msg) from exc

    def get_machines(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """List registered machines from the persistence store."""
        params: dict[str, Any] = {"limit": limit}
        if status:
            params["status"] = status
        try:
            with self._client() as client:
                resp = client.get(self._url("/machines"), params=params, headers=self._headers())
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"Failed to list machines ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"Machines endpoint error: {exc}") from exc

    def upsert_machine(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create or update a machine record."""
        try:
            with self._client() as client:
                resp = client.post(self._url("/machines"), json=payload, headers=self._headers())
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"Failed to save machine ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"Save machine error: {exc}") from exc

    def get_prediction_history(
        self,
        *,
        machine_id: str | None = None,
        risk_level: str | None = None,
        source: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Query persisted prediction history."""
        params: dict[str, Any] = {"limit": limit}
        if machine_id:
            params["machine_id"] = machine_id
        if risk_level:
            params["risk_level"] = risk_level
        if source:
            params["source"] = source
        try:
            with self._client() as client:
                resp = client.get(
                    self._url("/predictions/history"),
                    params=params,
                    headers=self._headers(),
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"Failed to load prediction history ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"Prediction history error: {exc}") from exc

    def trigger_retrain(
        self,
        *,
        trigger_reason: str = "manual",
        force: bool = False,
        fast: bool = True,
    ) -> dict[str, Any]:
        """Trigger automated model retraining via POST /retrain."""
        try:
            with self._client(timeout=max(self.timeout, 120.0)) as client:
                resp = client.post(
                    self._url("/retrain"),
                    json={"trigger_reason": trigger_reason, "force": force, "fast": fast},
                    headers=self._headers(),
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"Retrain failed ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"Retrain endpoint error: {exc}") from exc

    def get_retrain_history(self, *, limit: int = 25) -> dict[str, Any]:
        """Fetch automated retraining history."""
        try:
            with self._client() as client:
                resp = client.get(
                    self._url("/retrain/history"),
                    params={"limit": limit},
                    headers=self._headers(),
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"Retrain history failed ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"Retrain history error: {exc}") from exc

    def get_mqtt_status(self) -> dict[str, Any]:
        """Fetch MQTT ingestion service status and counters."""
        try:
            with self._client() as client:
                resp = client.get(self._url("/ingestion/mqtt/status"), headers=self._headers())
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"MQTT status failed ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"MQTT status error: {exc}") from exc

    def ingest_telemetry(self, topic: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit a simulated MQTT telemetry message through POST /ingestion/telemetry."""
        try:
            with self._client() as client:
                resp = client.post(
                    self._url("/ingestion/telemetry"),
                    json={"topic": topic, "payload": payload},
                    headers=self._headers(),
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            raise ApiClientError(
                f"Telemetry ingest failed ({exc.response.status_code}): {exc.response.text}"
            ) from exc
        except Exception as exc:
            raise ApiClientError(f"Telemetry ingest error: {exc}") from exc
