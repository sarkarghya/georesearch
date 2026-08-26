from __future__ import annotations

import ast
from pathlib import Path


def test_dataset_builders_have_no_runtime_http_clients() -> None:
    scripts = Path("scripts")
    for path in (
        scripts / "build_example_dataset.py",
        scripts / "build_bulk_example_dataset.py",
    ):
        tree = ast.parse(path.read_text(), filename=str(path))
        imported_modules = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        imported_modules.update(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )
        assert not {"httpx", "requests", "urllib.request"} & imported_modules
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "post", "put", "delete", "request"}
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in {"client", "http", "requests"}
            for node in ast.walk(tree)
        )
