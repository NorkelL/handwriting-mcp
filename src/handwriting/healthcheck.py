"""Healthcheck for the container: python -m handwriting.healthcheck (exit code 0 = healthy)."""
import sys
import urllib.request

try:
    urllib.request.urlopen("http://127.0.0.1:8770/health", timeout=5)
except Exception as e:  # noqa: BLE001
    print(e)
    sys.exit(1)
