"""
Run the code in the docs, so the tutorial can't drift from the package.

Each ```python block in a page runs in order, in one namespace. When a block
is followed by a ```text block, that block must match what the code printed.
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

from gdaas_sim import runner

DOCS = Path(__file__).resolve().parent.parent / "docs"
BLOCK = re.compile(r"```(\w+)\n(.*?)```", re.DOTALL)


def blocks(page: Path):
    """(code, expected output or None) for each python block in the page."""
    found = BLOCK.findall(page.read_text())
    out = []
    for i, (lang, body) in enumerate(found):
        if lang != "python":
            continue
        nxt = found[i + 1] if i + 1 < len(found) else None
        out.append((body, nxt[1] if nxt and nxt[0] == "text" else None))
    return out


@pytest.mark.parametrize("page", ["custom-scheduler.md"])
def test_doc_code_runs_and_prints_what_it_shows(page, monkeypatch):
    # The page registers schedulers; keep them out of the shared registry
    monkeypatch.setattr(runner, "SCHEDULERS", dict(runner.SCHEDULERS))
    monkeypatch.setattr(runner, "SCHEDULER_LABELS", dict(runner.SCHEDULER_LABELS))
    namespace: dict = {"__name__": "docs"}
    code_blocks = blocks(DOCS / page)
    assert code_blocks, f"no python blocks in {page}"
    for n, (code, expected) in enumerate(code_blocks, 1):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"{page}[block {n}]", "exec"), namespace)
        if expected is not None:
            assert buf.getvalue().rstrip() == expected.rstrip(), f"{page} block {n} output"
