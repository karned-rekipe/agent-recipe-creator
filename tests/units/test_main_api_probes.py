import json
import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from main_api import health, ready


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("probe", "expected"),
    [(health, {"status": "ok"}), (ready, {"status": "ready"})],
)
async def test_anonymous_probe_returns_only_status(probe, expected) -> None:
    response = await probe()

    assert response.status_code == 200
    assert json.loads(response.body) == expected
