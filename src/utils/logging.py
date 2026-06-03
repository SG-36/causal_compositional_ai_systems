import json
from pathlib import Path
from typing import Any, Dict, List


def save_json(data: Dict[str, Any], path: str) -> None:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("w") as f:
        json.dump(data, f, indent=2)


def save_list_as_csv(rows: List[Dict[str, Any]], path: str) -> None:
    """
    rows: list of dicts with same keys
    """
    from csv import DictWriter

    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    with path_obj.open("w", newline="") as f:
        writer = DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
