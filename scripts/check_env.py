"""Check that this machine is ready to run the project.

Usage:  uv run --env-file .env python scripts/check_env.py

Reads the local models to check from config/models.yaml.
Exit code is non-zero if a required check fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable

from ci_triage.config import load_model_routing

OK, FAIL, WARN = "\033[32mOK  \033[0m", "\033[31mFAIL\033[0m", "\033[33mWARN\033[0m"
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
REQUIRED_MODELS = sorted(load_model_routing().local_ollama_models())


# Some APIs sit behind Cloudflare, which rejects Python's default "Python-urllib" user agent
# with HTTP 403. Sending a normal user agent avoids that false failure.
USER_AGENT = "ci-triage-agents-check-env/0.1"


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def check_python() -> tuple[str, str]:
    v = sys.version_info
    return (OK if v >= (3, 12) else FAIL), f"Python {v.major}.{v.minor}.{v.micro}"


def check_gpu() -> tuple[str, str]:
    if not shutil.which("nvidia-smi"):
        return WARN, "nvidia-smi not found: Ollama will run on CPU (slow, but works)"
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return (OK if out.returncode == 0 else WARN), out.stdout.strip() or out.stderr.strip()


def check_ollama() -> tuple[str, str]:
    try:
        status, body = _get(f"{OLLAMA_URL}/api/tags")
    except (urllib.error.URLError, TimeoutError):
        return FAIL, f"Ollama not reachable at {OLLAMA_URL}. Is `ollama serve` running?"
    if status != 200:
        return FAIL, f"Ollama returned HTTP {status}"
    pulled = {m["name"] for m in json.loads(body).get("models", [])}
    # Ollama reports untagged pulls as "<name>:latest"
    missing = [m for m in REQUIRED_MODELS if m not in pulled and f"{m}:latest" not in pulled]
    if missing:
        return FAIL, f"Missing models: {', '.join(missing)}. Run `ollama pull <model>`."
    return OK, f"Ollama up, models present: {', '.join(REQUIRED_MODELS)}"


def check_groq() -> tuple[str, str]:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return FAIL, "GROQ_API_KEY not set (create one at console.groq.com)"
    try:
        status, body = _get(
            "https://api.groq.com/openai/v1/models", {"Authorization": f"Bearer {key}"}
        )
    except (urllib.error.URLError, TimeoutError) as e:
        return WARN, f"Could not reach Groq: {e}"
    if status == 200:
        return OK, "Groq key valid"
    if status == 401:
        return FAIL, "Groq says the key is invalid (HTTP 401). Recreate it at console.groq.com"
    detail = body.decode("utf-8", errors="replace").strip()[:200]
    return FAIL, f"Groq refused the request (HTTP {status}): {detail or 'no details'}"


def check_optional(var: str, purpose: str) -> tuple[str, str]:
    return (OK, f"{var} set") if os.environ.get(var) else (WARN, f"{var} not set ({purpose})")


CHECKS: list[tuple[str, Callable[[], tuple[str, str]]]] = [
    ("python", check_python),
    ("gpu", check_gpu),
    ("ollama", check_ollama),
    ("groq", check_groq),
    ("gemini", lambda: check_optional("GEMINI_API_KEY", "fallback model, optional")),
    ("langfuse", lambda: check_optional("LANGFUSE_PUBLIC_KEY", "tracing, needed from step 4")),
]


def main() -> int:
    failed = False
    for name, fn in CHECKS:
        status, msg = fn()
        failed |= status == FAIL
        print(f"[{status}] {name:<9} {msg}")
    print("\nAll required checks passed." if not failed else "\nFix the FAIL items above.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
