"""Run a Python module against a fresh loopback-only disposable PostgreSQL database."""

import os
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(args: list[str]) -> int:
    if not args:
        raise SystemExit("Usage: python scripts/with_postgres.py MODULE [ARGS ...]")

    project = f"contextcompiler-{secrets.token_hex(6)}"
    compose = ["docker", "compose", "-f", str(ROOT / "compose.yaml"), "-p", project]
    app_password = secrets.token_urlsafe(32)
    compose_env = {
        **os.environ,
        "CONTEXTCOMPILER_PG_ADMIN_PASSWORD": secrets.token_urlsafe(32),
        "CONTEXTCOMPILER_PG_APP_PASSWORD": app_password,
    }

    try:
        subprocess.run(
            [*compose, "up", "--wait", "--wait-timeout", "60"],
            env=compose_env,
            check=True,
        )
        endpoint = subprocess.check_output(
            [*compose, "port", "postgres", "5432"], env=compose_env, text=True
        ).strip()
        host, _, port = endpoint.rpartition(":")
        if host != "127.0.0.1" or not port.isdecimal():
            raise RuntimeError("Expected one loopback-only PostgreSQL endpoint")
        url = (
            f"postgresql+psycopg://contextcompiler_app:{app_password}@{host}:{port}/contextcompiler"
        )
        result = subprocess.run(
            [sys.executable, "-m", *args],
            env={**os.environ, "DATABASE_URL": url},
            cwd=ROOT,
            check=False,
        )
        return result.returncode
    finally:
        subprocess.run([*compose, "down"], env=compose_env, check=True)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(130)
