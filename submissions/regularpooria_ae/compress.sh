#!/usr/bin/env bash
# Build archive.zip from the original videos using a trained checkpoint (nncodec/train.py).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SUB_NAME="$(basename "$HERE")"

CKPT="${CKPT:-$ROOT/runs/cpu_v1/ckpt.pt}"
IN_DIR="$ROOT/videos"
VIDEO_NAMES_FILE="$ROOT/public_test_video_names.txt"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt) CKPT="$2"; shift 2 ;;
    --in-dir|--in_dir) IN_DIR="${2%/}"; shift 2 ;;
    --video-names-file|--video_names_file) VIDEO_NAMES_FILE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; echo "Usage: $0 [--ckpt <ckpt.pt>] [--in-dir <dir>] [--video-names-file <file>]" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
python -m "submissions.${SUB_NAME}.compress" --ckpt "$CKPT" --in-dir "$IN_DIR" --video-names-file "$VIDEO_NAMES_FILE" --out-dir "$HERE"
