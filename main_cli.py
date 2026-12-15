from adapters.input.fastapi.security import validate_local_only_entrypoint
from adapters.input.cli.recipe_cli import app

if __name__ == "__main__":
    validate_local_only_entrypoint()
    app()
