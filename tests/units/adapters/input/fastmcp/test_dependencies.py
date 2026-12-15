from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from adapters.input.fastmcp.dependencies import _agent_storage_context, _pin_session
from arclith.domain.models.tenant import (
    AdapterTenantCoords,
    TenantContext as StorageContext,
)
from domain.models.tenant_context import TenantContext

TENANT_A = UUID("fc880718-cfc4-57e4-b7c5-2ceaad4199af")
TENANT_B = UUID("dc18b14d-54b5-48a5-b865-2ea4f517e22f")
MEMBERSHIP_A = UUID("8ec10692-f31b-5aba-9771-1b9da653c33e")


def _context(tenant_id: UUID) -> TenantContext:
    return TenantContext(
        user_id="keycloak-user",
        tenant_id=tenant_id,
        membership_id=MEMBERSHIP_A,
        roles=frozenset({"member"}),
        request_id="request-a",
    )


async def test_session_binding_rejects_tenant_switch() -> None:
    ctx = MagicMock()
    ctx.get_state = AsyncMock(
        return_value={
            "user_id": "keycloak-user",
            "tenant_id": str(TENANT_A),
            "membership_id": str(MEMBERSHIP_A),
        }
    )
    ctx.set_state = AsyncMock()

    with pytest.raises(PermissionError, match="cross_tenant_session_forbidden"):
        await _pin_session(ctx, _context(TENANT_B))

    ctx.set_state.assert_not_awaited()


def test_agent_storage_uses_its_dedicated_physical_database() -> None:
    source = StorageContext(
        adapters={
            "mongodb": AdapterTenantCoords(
                params={
                    "uri": "mongodb://mongo",
                    "agent_recipe_creator_db_name": "tenant_recipe_agent",
                }
            )
        }
    )

    resolved = _agent_storage_context(source)
    mongodb = resolved.get("mongodb")

    assert mongodb is not None
    assert mongodb.get("db_name") == "tenant_recipe_agent"
