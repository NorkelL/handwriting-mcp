#!/usr/bin/env bash
# One-time setup: Python environment (.venv) with the right PyTorch build, dependencies and the base model.
#
#   scripts/setup.sh                 # auto-detect: NVIDIA (CUDA) -> AMD (ROCm) -> CPU
#   scripts/setup.sh --gpu cuda|rocm|cpu
#
# Needs: Python 3.10-3.13 (or uv, which brings its own Python), libcairo (for PNG export) and poppler-utils
# (pdftoppm, for Goodnotes previews). Training needs a GPU; serving the MCP server runs fine on the CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

TORCH_VERSION="2.9.1"
GPU=""
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 1 ;;
  esac
done

if [ -z "$GPU" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then GPU=cuda
  elif [ -e /dev/kfd ] && { command -v rocminfo >/dev/null 2>&1 || [ -d /opt/rocm ]; }; then GPU=rocm
  else GPU=cpu; fi
  echo "Detected: $GPU (override with --gpu cuda|rocm|cpu)"
fi
case "$GPU" in
  cuda) INDEX="https://download.pytorch.org/whl/cu128" ;;
  rocm) INDEX="https://download.pytorch.org/whl/rocm6.4" ;;
  cpu)  INDEX="https://download.pytorch.org/whl/cpu" ;;
  *) echo "--gpu must be cuda, rocm or cpu"; exit 1 ;;
esac

# --- Python environment
if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv --python 3.12 .venv
  PIP=(uv pip install --python .venv/bin/python)
else
  PY=""
  for c in python3.12 python3.13 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,13)))'; then PY="$c"; break; fi
  done
  [ -n "$PY" ] || { echo "Need Python 3.10-3.13 (or install uv: https://docs.astral.sh/uv/)"; exit 1; }
  [ -d .venv ] || "$PY" -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
  PIP=(.venv/bin/python -m pip install)
fi

echo "Installing PyTorch $TORCH_VERSION ($GPU) ..."
"${PIP[@]}" "torch==$TORCH_VERSION" --index-url "$INDEX"
echo "Installing dependencies ..."
"${PIP[@]}" -r requirements.txt

# --- base model (downloaded from the upstream repository, not redistributed here)
.venv/bin/python scripts/download_base_model.py

# --- checks
echo
.venv/bin/python - <<'EOF'
import torch
gpu = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if gpu else "-"
print(f"PyTorch {torch.__version__}, GPU available: {gpu} ({name})")
if not gpu:
    print("  -> fine for serving; training would run on the CPU (very slow).")
try:
    import cairosvg  # noqa: F401  (needs the system library libcairo)
    print("cairosvg: ok")
except Exception as e:
    print("cairosvg: MISSING system library libcairo ->", e)
    print("  install it, e.g. 'sudo apt install libcairo2' / 'sudo pacman -S cairo' / 'brew install cairo'")
EOF
if command -v pdftoppm >/dev/null 2>&1; then echo "pdftoppm: ok"; else
  echo "pdftoppm: missing (only needed for Goodnotes previews) -> install poppler-utils / poppler"; fi
echo
echo "Setup done. Quick test:  .venv/bin/python scripts/smoke_test.py"
