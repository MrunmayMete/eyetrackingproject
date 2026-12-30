#!/usr/bin/env bash
# Double-click launcher for macOS and Linux.
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done

if [ -z "$PY" ]; then
    echo
    echo "  Python is not installed."
    echo "  Get it from https://www.python.org/downloads then run this again."
    echo
    read -r -p "  Press Enter to close."
    exit 1
fi

echo
echo "  Starting AOI Analyzer..."
echo "  Keep this window open while you work. Press Ctrl-C to stop."
echo

"$PY" web_server.py
