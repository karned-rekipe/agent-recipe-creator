from pathlib import Path

from arclith import Arclith

from adapters.input.fastapi.security import validate_security_mode
from adapters.input.fastmcp.authorization import build_mcp_auth_provider
from adapters.input.fastmcp.tools import register_tools
from infrastructure.logging_setup import setup_logging

_logger = setup_logging()

arclith = Arclith(Path(__file__).parent / "config.yaml")
validate_security_mode()
_logger.info(
    "🚀 MCP HTTP server starting",
    host=arclith.config.mcp.host,
    port=arclith.config.mcp.port,
)
mcp = arclith.fastmcp(
    "Rekipe - Recipe Creator Agent",
    auth=build_mcp_auth_provider(),
)
register_tools(mcp, arclith)

if __name__ == "__main__":
    arclith.run_with_probes(
        lambda: arclith.run_mcp_http(mcp),
        transports=["mcp_http"],
    )
