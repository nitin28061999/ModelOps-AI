
import os
from typing import Any

import httpx


class APIError(Exception):
    """Raised when a ModelOps API request fails."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class ModelOpsAPIClient:
    """Authenticated HTTP client for the ModelOps AI API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 10.0,
    ):
        self.base_url = (
            base_url
            or os.getenv("MODELOPS_API_URL", "http://localhost:8010")
        ).rstrip("/")

        self.api_key = api_key or os.getenv("MODELOPS_API_KEY", "")

        if not self.api_key:
            raise ValueError("MODELOPS_API_KEY environment variable is required")

        self.client = httpx.Client(
            base_url=self.base_url,
            headers={"X-API-Key": self.api_key},
            timeout=timeout,
        )

    def request(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> Any:
        """Send an authenticated request and return its JSON response."""

        try:
            response = self.client.request(
                method,
                path,
                **kwargs,
            )
        except httpx.TimeoutException as exc:
            raise APIError(0, "ModelOps API request timed out") from exc
        except httpx.RequestError as exc:
            raise APIError(0, "Could not connect to ModelOps API") from exc

        if not response.is_success:
            try:
                payload = response.json()
                detail = (
                    payload.get("detail", response.text)
                    if isinstance(payload, dict)
                    else response.text
                )
            except ValueError:
                detail = response.text

            raise APIError(response.status_code, str(detail))

        if response.status_code == 204 or not response.content:
            return None

        try:
            return response.json()
        except ValueError as exc:
            raise APIError(
                response.status_code,
                "ModelOps API returned an invalid JSON response",
            ) from exc

    def get(self, path: str, **kwargs: Any) -> Any:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Any:
        return self.request("POST", path, **kwargs)

    def put(self, path: str, **kwargs: Any) -> Any:
        return self.request("PUT", path, **kwargs)

    def patch(self, path: str, **kwargs: Any) -> Any:
        return self.request("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> Any:
        return self.request("DELETE", path, **kwargs)

    def close(self) -> None:
        """Close the underlying HTTP client."""

        self.client.close()
