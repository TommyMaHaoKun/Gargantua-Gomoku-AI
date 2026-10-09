"""Assemble the Cloud Run build context from bundle.zip (code + weights).

Extracts the private bundle next to the Dockerfile so `gcloud run deploy --source`
can build the image. The context contains weights; it is gitignored and must
never be committed or pushed to a public repo.
"""
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "private_bundle" / "bundle.zip"
CTX = HERE / "context"


def main():
    assert BUNDLE.is_file(), f"missing {BUNDLE}; run private_bundle/build_bundle.py first"
    if CTX.exists():
        shutil.rmtree(CTX)
    CTX.mkdir(parents=True)
    with zipfile.ZipFile(BUNDLE) as zf:
        zf.extractall(CTX)
    shutil.copy2(HERE / "Dockerfile", CTX / "Dockerfile")
    shutil.copy2(HERE / "run_app.py", CTX / "run_app.py")
    (CTX / ".dockerignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    print("build context ready:", CTX)
    print("contents:", sorted(p.name for p in CTX.iterdir()))


if __name__ == "__main__":
    main()
