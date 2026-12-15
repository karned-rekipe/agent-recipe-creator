import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import RootModel

from application.security.caller_identity import (
    CallerIdentity,
    reset_current_caller_identity,
    set_current_caller_identity,
)
from adapters.output.ocr.mcp_ocr_client import MCPOCRClient, _result_data
from adapters.output.recipe_agent._mcp_registry import _MCPRecipeRegistry


@pytest.fixture(autouse=True)
def caller_identity():
    token = set_current_caller_identity(
        CallerIdentity(
            authorization="Bearer caller-token",
            tenant_id="fc880718-cfc4-57e4-b7c5-2ceaad4199af",
            request_id="request-test",
        )
    )
    try:
        yield
    finally:
        reset_current_caller_identity(token)


def test_ocr_result_data_supports_all_fastmcp_shapes():
    assert _result_data(SimpleNamespace(data={"text": "x"}, structured_content=None, content=[])) == {"text": "x"}
    assert _result_data(SimpleNamespace(data=None, structured_content={"result": {"text": "y"}}, content=[])) == {"text": "y"}
    assert _result_data(SimpleNamespace(data=None, structured_content={"text": "z"}, content=[])) == {"text": "z"}
    block = SimpleNamespace(text=json.dumps({"text": "t"}))
    assert _result_data(SimpleNamespace(data=None, structured_content=None, content=[block])) == {"text": "t"}
    assert _result_data(SimpleNamespace(data=None, structured_content=None, content=[])) is None


async def test_ocr_client_calls_tool(monkeypatch):
    captured = {}

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def call_tool(self, name, arguments, **kwargs):
            captured.update(name=name, arguments=arguments)
            return SimpleNamespace(data={"text": "Texte OCR suffisamment long"}, structured_content=None, content=[])

    monkeypatch.setattr("adapters.output.ocr.mcp_ocr_client.fastmcp.Client", _Client)
    result = await MCPOCRClient("http://ocr/mcp").extract(image_url="https://example.test/image.jpg")
    assert result.startswith("Texte OCR")
    assert captured["name"] == "extract_recipe_text"


async def test_ocr_client_replaces_an_oversized_mcp_error_with_a_user_message(monkeypatch):
    response = httpx.Response(413, request=httpx.Request("POST", "http://ocr/mcp"))

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def call_tool(self, *args, **kwargs):
            error = httpx.HTTPStatusError(
                "413 Content Too Large",
                request=response.request,
                response=response,
            )
            raise ExceptionGroup("MCP request failed", [error])

    monkeypatch.setattr("adapters.output.ocr.mcp_ocr_client.fastmcp.Client", _Client)

    with pytest.raises(ValueError, match="10 Mo maximum"):
        await MCPOCRClient("http://ocr/mcp").extract(
            image_base64="YQ==",
            image_media_type="image/jpeg",
        )


@pytest.mark.parametrize(
    ("technical_message", "user_message"),
    [
        (
            "Error calling tool 'extract_recipe_text': Unsupported document type; use PDF or JPEG",
            "Ce format d’image n’est pas pris en charge",
        ),
        (
            "Error calling tool 'extract_recipe_text': Invalid or unsupported image content",
            "La photo est illisible",
        ),
        (
            "Error calling tool 'extract_recipe_text': Image dimensions are too large",
            "Les dimensions de la photo sont trop importantes",
        ),
    ],
)
async def test_ocr_client_replaces_technical_tool_errors_with_user_messages(
    monkeypatch,
    technical_message,
    user_message,
):
    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def call_tool(self, *args, **kwargs):
            raise RuntimeError(technical_message)

    monkeypatch.setattr("adapters.output.ocr.mcp_ocr_client.fastmcp.Client", _Client)

    with pytest.raises(ValueError, match=user_message):
        await MCPOCRClient("http://ocr/mcp").extract(
            image_base64="YQ==",
            image_media_type="image/heic",
        )


async def test_recipe_registry_call_and_public_wrappers(monkeypatch):
    registry = _MCPRecipeRegistry("http://recipe/mcp")
    calls = []

    async def fake_call(name, args):
        calls.append((name, args))
        return {"uuid": "id"}

    monkeypatch.setattr(registry, "_call", fake_call)
    await registry.create_ingredient("farine", "g")
    await registry.create_equipment("fouet")
    await registry.create_recipe({"name": "Cake"})
    await registry.get_recipe("id")
    await registry.normalize_origin_country("XK")
    await registry.update_recipe("id", {"name": "Cake"})
    await registry.generate_recipe_image("id")
    await registry.list_tags()
    assert [name for name, _ in calls] == [
        "create_ingredient",
        "create_equipment",
        "create_recipe",
        "get_recipe",
        "normalize_origin_country",
        "update_recipe",
        "generate_recipe_image",
        "list_tags",
    ]
    assert calls[6] == (
        "generate_recipe_image",
        {"uuid": "id", "replace_existing": False},
    )


async def test_recipe_registry_mcp_transport_result(monkeypatch):
    captured = {}

    class _Client:
        def __init__(self, *args, **kwargs):
            captured["headers"] = args[0].headers

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def call_tool(self, name, args, **kwargs):
            return SimpleNamespace(data={"uuid": "recipe-1"}, structured_content=None, content=[])

    monkeypatch.setattr("adapters.output.recipe_agent._mcp_registry.fastmcp.Client", _Client)
    registry = _MCPRecipeRegistry("http://recipe/mcp")
    token = set_current_caller_identity(
        CallerIdentity(
            authorization="Bearer caller-token",
            tenant_id="fc880718-cfc4-57e4-b7c5-2ceaad4199af",
            request_id="request-a",
        )
    )
    try:
        assert await registry.get_recipe("recipe-1") == {"uuid": "recipe-1"}
    finally:
        reset_current_caller_identity(token)
    assert captured["headers"] == {
        "X-Rekipe-Tenant-Id": "fc880718-cfc4-57e4-b7c5-2ceaad4199af",
        "X-Request-Id": "request-a",
        "Authorization": "Bearer caller-token",
    }


async def test_recipe_registry_converts_generated_root_models(monkeypatch):
    class IngredientResult(RootModel[dict[str, str]]):
        pass

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def call_tool(self, name, args, **kwargs):
            return SimpleNamespace(
                data=[IngredientResult({"uuid": "ingredient-1", "name": "oeuf"})],
                structured_content={"result": [{"uuid": "ingredient-1", "name": "oeuf"}]},
                content=[],
            )

    monkeypatch.setattr("adapters.output.recipe_agent._mcp_registry.fastmcp.Client", _Client)
    registry = _MCPRecipeRegistry("http://recipe/mcp")
    assert await registry.list_ingredients("oeuf") == [{"uuid": "ingredient-1", "name": "oeuf"}]
