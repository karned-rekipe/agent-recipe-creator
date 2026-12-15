from pathlib import Path

from arclith import Arclith
from fastapi import status
from fastapi.responses import JSONResponse
from adapters.input.fastapi.router import register_routers
from adapters.input.fastapi.security import (
    api_documentation_kwargs,
    validate_security_mode,
)

arclith = Arclith(Path(__file__).parent / "config.yaml")
validate_security_mode()
app = arclith.fastapi(**api_documentation_kwargs(arclith.config.api.host))


@app.get("/health", include_in_schema=False)
async def health() -> JSONResponse:
    """Anonymous liveness probe; it exposes no business or configuration data."""

    return JSONResponse({"status": "ok"}, status_code=status.HTTP_200_OK)


@app.get("/ready", include_in_schema=False)
async def ready() -> JSONResponse:
    """Anonymous readiness probe; dependencies are resolved lazily per request."""

    return JSONResponse({"status": "ready"}, status_code=status.HTTP_200_OK)


register_routers(app, arclith)

if __name__ == "__main__":
    arclith.run_api("main_api:app")
