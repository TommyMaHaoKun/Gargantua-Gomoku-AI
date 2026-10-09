"""Public bootstrap for the Gargantua online Space.

Contains no weights and no engine source. On startup it pulls a private bundle
(inference package + trained weights + server_core.py) from a private HF repo
using the HF_TOKEN secret, unpacks it to a temp dir, and hands control to
server_core.serve() on port 7860. Everything proprietary stays in the private
repo; this file is the only thing the public Space reveals.
"""
import importlib.util
import os
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN secret is not set on this Space.")
    repo = os.environ.get("BUNDLE_REPO", "TommyNUKOAAM/gargantua-online-private")
    bundle_file = os.environ.get("BUNDLE_FILE", "bundle.zip")

    work = Path("/tmp/gargantua")
    work.mkdir(parents=True, exist_ok=True)

    archive = hf_hub_download(repo_id=repo, filename=bundle_file, repo_type="model",
                              token=token, local_dir=str(work / "download"))
    root = work / "unpacked"
    with zipfile.ZipFile(archive) as zf:
        # Reject path traversal before extracting anything.
        for name in zf.namelist():
            target = (root / name).resolve()
            if not str(target).startswith(str(root.resolve())):
                raise SystemExit(f"Unsafe path in bundle: {name}")
        zf.extractall(root)

    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("server_core", root / "server_core.py")
    server_core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_core)

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    model_path = root / "latest.pt"
    server_core.serve(host=host, port=port, model_path=model_path)


if __name__ == "__main__":
    main()
