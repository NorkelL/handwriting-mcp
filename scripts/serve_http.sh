#!/usr/bin/env bash
# Runs the MCP server in HTTP mode without Docker, reading settings from .env.
#   scripts/serve_http.sh            -> http://0.0.0.0:<HANDWRITING_PORT>/mcp/<HANDWRITING_MCP_SECRET>
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "${HANDWRITING_MCP_SECRET:-}" ]; then
  echo "WARNING: HANDWRITING_MCP_SECRET is empty -> the server is reachable at /mcp without a secret." >&2
fi
exec bin/handwriting-mcp --http --port "${HANDWRITING_PORT:-8770}"
