from pathlib import Path

from arclith import Arclith

from adapters.input.fastapi.security import validate_local_only_entrypoint
from adapters.input.fastmcp.dependencies import enable_local_stdio_context
from adapters.input.fastmcp.tools import register_tools
from infrastructure.logging_setup import setup_logging

_logger = setup_logging()

arclith = Arclith(Path(__file__).parent / "config.yaml")
validate_local_only_entrypoint()
enable_local_stdio_context()
_logger.info("🚀 MCP stdio server starting")
mcp = arclith.fastmcp("Rekipe - Recipe Creator Agent")
register_tools(mcp, arclith)

if __name__ == "__main__":
    mcp.run(transport="stdio")
