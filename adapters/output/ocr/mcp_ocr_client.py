import json
from typing import Any

import fastmcp
import httpx
from fastmcp.client.transports import StreamableHttpTransport

from application.security.caller_identity import downstream_headers
from domain.ports.recipe_ocr import RecipeOCRPort


class MCPOCRClient(RecipeOCRPort):
    def __init__(self, url: str, timeout_seconds: float = 120.0) -> None:
        self._url = url
        self._timeout_seconds = timeout_seconds

    async def extract(
        self,
        *,
        image_url: str | None = None,
        image_base64: str | None = None,
        image_media_type: str | None = None,
    ) -> str:
        try:
            transport = StreamableHttpTransport(
                self._url,
                headers=downstream_headers(),
            )
            async with fastmcp.Client(
                transport, timeout=self._timeout_seconds
            ) as client:
                result = await client.call_tool(
                    "extract_recipe_text",
                    {
                        "image_url": image_url,
                        "image_base64": image_base64,
                        "image_media_type": image_media_type,
                    },
                    timeout=self._timeout_seconds,
                )
        except Exception as exc:
            if _contains_http_status(exc, 413):
                raise ValueError(
                    "La photo est trop volumineuse pour être analysée. "
                    "Utilisez une image de 10 Mo maximum."
                ) from exc
            user_message = _ocr_user_message(exc)
            if user_message is not None:
                raise ValueError(user_message) from exc
            raise
        payload = _result_data(result)
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise RuntimeError("OCR service returned an invalid response")
        text = payload["text"].strip()
        if len(text) < 10:
            raise RuntimeError("OCR service did not extract usable recipe text")
        return text


def _result_data(result: Any) -> Any:
    if result.data is not None:
        return result.data
    if result.structured_content:
        if set(result.structured_content) == {"result"}:
            return result.structured_content["result"]
        return result.structured_content
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    return None


def _contains_http_status(exc: BaseException, status_code: int) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == status_code
    if isinstance(exc, BaseExceptionGroup):
        return any(
            _contains_http_status(child, status_code) for child in exc.exceptions
        )
    return False


def _ocr_user_message(exc: BaseException) -> str | None:
    if isinstance(exc, BaseExceptionGroup):
        for child in exc.exceptions:
            message = _ocr_user_message(child)
            if message is not None:
                return message
        return None

    detail = str(exc).lower()
    if "unsupported document type" in detail or "unsupported image type" in detail:
        return (
            "Ce format d’image n’est pas pris en charge. Utilisez PDF, JPEG, PNG, "
            "WebP, GIF, HEIC, HEIF, AVIF, BMP ou TIFF."
        )
    if "invalid or unsupported image content" in detail:
        return "La photo est illisible ou son format est invalide."
    if "image dimensions are too large" in detail:
        return "Les dimensions de la photo sont trop importantes pour être analysées."
    if "image remains too large after conversion" in detail:
        return "La photo reste trop volumineuse après conversion. Utilisez une image plus petite."
    return None
