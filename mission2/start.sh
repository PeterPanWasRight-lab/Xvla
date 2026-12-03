#!/usr/bin/env bash
# 默认 dry-run；只有显式传 --execute 且配置标定完整时才可能运动。
set -euo pipefail
MISSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
XVLA_ROOT="${XVLA_ROOT:-$(cd -- "$MISSION_DIR/.." && pwd)}"
VISION_ROOT="${VISION_ROOT:-/home/gm/Project/vision}"
PYTHON="${PYTHON:-$VISION_ROOT/.venv-yolo/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  printf '找不到可执行的视觉 Python：%s\n' "$PYTHON" >&2
  exit 2
fi
export PYTHONPATH="$XVLA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$VISION_ROOT"
exec "$PYTHON" "$MISSION_DIR/run_mission2.py" \
  --config "${MISSION2_CONFIG:-$MISSION_DIR/waypoints.json}" \
  --vision-root "$VISION_ROOT" "$@"
