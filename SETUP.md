# Machine setup (Windows + WSL2, GTX 1650)

Do every step in order. Commands in `PowerShell` blocks run in Windows PowerShell **as
Administrator**; everything else runs inside the Ubuntu (WSL) terminal.

## 1. WSL2 and Ubuntu

```powershell
wsl --install -d Ubuntu-24.04
```

Restart when asked, open "Ubuntu" from the Start menu, and create a Linux username and password.
Then update it:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git build-essential curl unzip
```

Keep the project inside the Linux filesystem (`~/projects/...`), not under `/mnt/c/...`.
File access across the boundary is many times slower.

## 2. GPU inside WSL

Install the latest **NVIDIA Game Ready or Studio driver on Windows** (from nvidia.com or the
NVIDIA app). Do **not** install a Linux NVIDIA driver inside WSL: the Windows driver is shared
with WSL automatically.

```bash
nvidia-smi   # should show "NVIDIA GeForce GTX 1650" with 4096MiB
```

## 3. Ollama and the local models

```bash
sudo apt install -y zstd     # the Ollama installer needs it
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3:1.7b          # supervisor + reporter
ollama pull nomic-embed-text    # embeddings for past-failure search
ollama run qwen3:1.7b --think=false --verbose "Reply with one word: ready"
ollama ps                       # PROCESSOR must say 100% GPU
```

Why `qwen3:1.7b`: on a 4 GB GTX 1650, `qwen3.5:2b` (3.0 GB loaded) ran 37%/63% CPU/GPU and
`phi4-mini` ran 26%/74%. A partial CPU split runs at roughly CPU speed. `qwen3:1.7b` loads at
1.7 GB, runs 100% on GPU at ~63-72 tokens/s, and answers a short prompt in under 1 s once warm.

## 4. Python tooling (uv)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv python install 3.12
```

uv replaces pip, venv and pyenv: one tool, a lock file, and fast installs.

## 5. Get the project and install

```bash
mkdir -p ~/projects && cd ~/projects
# unzip the scaffold here, then:
cd ci-triage-agents
uv sync                 # creates .venv from uv.lock
uv run pytest           # 16 tests should pass
```

Keep `uv.lock` committed: CI installs from it, so local and CI use identical versions.

## 6. API keys (all free)

| Service | Where | Variable |
|---|---|---|
| Groq | console.groq.com → API Keys | `GROQ_API_KEY` |
| Gemini (fallback) | aistudio.google.com → Get API key | `GEMINI_API_KEY` |
| Langfuse (step 4) | cloud.langfuse.com → new project → API keys | `LANGFUSE_*` |

```bash
cp .env.example .env
nano .env     # paste keys
uv run --env-file .env python scripts/check_env.py
```

## 7. Git, pre-commit and GitHub

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git init -b main
uv run pre-commit install        # lint + format run on every commit
git add .
git commit -m "chore: project scaffold"
```

Install the GitHub CLI and publish the repo:

```bash
sudo apt install -y gh
gh auth login
gh repo create ci-triage-agents --public --source=. --push
```

Open the repo's **Actions** tab: the `ci` workflow should go green.

## 8. Editor

Install VS Code on Windows with the **WSL** extension, then from the project folder in Ubuntu run
`code .`. Add the **Python** and **Ruff** extensions, and pick `.venv/bin/python` as the interpreter.
