#!/usr/bin/env bash
set -euo pipefail
export NANO_BIND=0.0.0.0
export NANO_ALLOW_OPEN_BIND=1
export NANO_PIN_PROMPT_INCLUDES='You are "Magi AI", a smart home AI (via Home Assistant) and general knowledge assistant.'
exec /home/saren/.local/bin/nosia-nano serve "${1:-8000}"
