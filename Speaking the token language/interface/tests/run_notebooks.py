"""Execute the unmodified class notebooks against the URL supplied by the instructor."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[2] / "python notebook"
if not os.getenv("WORKSHOP_URL"):
    raise SystemExit("Set WORKSHOP_URL to a running test workshop first.")
for path in sorted(root.glob("[0-9][0-9]_*.ipynb")):
    with path.open(encoding="utf-8") as file:
        notebook = nbformat.read(file, as_version=4)
    nbformat.validate(notebook)
    NotebookClient(notebook, timeout=600, kernel_name="python3").execute(cwd=str(root))
    print(path.name, "passed", flush=True)
