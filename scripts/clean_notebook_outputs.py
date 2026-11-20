"""Strip saved outputs from Jupyter notebooks passed on the command line."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def strip_outputs(path: Path) -> bool:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            if cell.get("outputs"):
                cell["outputs"] = []
                changed = True
            if cell.get("execution_count") is not None:
                cell["execution_count"] = None
                changed = True
    if changed:
        path.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
    return changed


def main() -> int:
    invalid: list[str] = []
    changed_paths: list[str] = []
    for argument in sys.argv[1:]:
        path = Path(argument)
        if path.suffix.casefold() != ".ipynb":
            continue
        try:
            if strip_outputs(path):
                changed_paths.append(str(path))
        except (OSError, json.JSONDecodeError) as exc:
            invalid.append(f"{path}: {exc}")

    for path in changed_paths:
        print(f"Stripped saved cell outputs: {path}")
    for error in invalid:
        print(error, file=sys.stderr)
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
