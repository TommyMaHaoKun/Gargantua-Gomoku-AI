"""Cloud Run entrypoint. Serves /move + /health on $PORT (default 8080)."""
import os
from pathlib import Path
import server_core

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    server_core.serve(host="0.0.0.0", port=port, model_path=Path("/app/latest.pt"))
