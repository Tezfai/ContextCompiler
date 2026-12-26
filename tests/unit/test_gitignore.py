"""Verify private-vs-public repository exclusions without mutating files."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_repository_exclusions() -> None:
    private = {
        "ARCHITECTURE_GUIDE.md",
        "TECH_STACK.md",
        "PROJECT_INITIALIZATION.md",
        "AGENTS.md",
        "JOURNAL.md",
        "ROADMAP.md",
        "DECISIONS.md",
        "INTEGRATIONS.md",
        "BENCHMARK_PLAN.md",
        "notes.md",
        "docs/AGENTS.md",
        "docs/TECH_STACK.md",
        "docs/BENCHMARK_PLAN.md",
        "docs/notes.private.md",
        ".env",
        ".env.local",
        "apps/web/.env.production",
        ".local/indexes/corpus.faiss",
        ".local/benchmarks/run.jsonl",
        "indexes/default.faiss",
        "vector_index.faiss",
        "benchmarks/raw/run.jsonl",
        "benchmarks/reports/summary.html",
        "benchmarks/results/unreviewed.json",
        "compose.override.yaml",
        "secrets/api.key",
        "credentials.json",
        "dist/context_compiler.whl",
        ".venv/pyvenv.cfg",
        "coverage.xml",
    }
    public = {
        "README.md",
        "ARCHITECTURE.md",
        "BENCHMARK.md",
        ".env.example",
        ".gitignore",
        ".gitattributes",
        "pyproject.toml",
        "uv.lock",
        "compose.yaml",
        "infra/postgres/init.sql",
        "scripts/with_postgres.py",
        ".github/workflows/ci.yml",
        "src/context_compiler/__init__.py",
    }
    output = subprocess.check_output(
        ["git", "check-ignore", "--no-index", "--", *sorted(private | public)],
        cwd=REPO_ROOT,
        text=True,
    )
    assert set(output.splitlines()) == private


def test_no_ignored_files_in_index() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files", "--cached", "--ignored", "--exclude-from=.gitignore"],
        cwd=REPO_ROOT,
        text=True,
    )
    assert not tracked, f"Files tracked despite repository exclusions: {tracked}"
