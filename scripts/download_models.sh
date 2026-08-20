#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
DEST_ROOT=${1:-"$PROJECT_ROOT/assets"}
BASE_URL=https://archive.spacemit.com/spacemit-ai/model_zoo/vision

download() {
    local directory=$1
    local filename=$2
    local destination="$DEST_ROOT/$directory/$filename"
    mkdir -p -- "$(dirname -- "$destination")"
    if [[ ! -s "$destination" ]]; then
        echo "Downloading $directory/$filename"
        curl -fL --retry 3 --connect-timeout 10 \
            -o "$destination.part" \
            "$BASE_URL/$directory/$filename"
        mv -f -- "$destination.part" "$destination"
    fi
}

download yolov11 yolo11n.q.onnx
download yolov11 yolo11s.q.onnx
download yolo12 yolo12n.q.onnx
download yolo26 yolo26n.q.onnx
download yolov5 yolov5n.q.onnx
download yolov5 yolov5s.q.onnx
download yolov8_pose yolov8n-pose.q.onnx
download yolov8_pose yolov8s-pose.q.onnx
download yolov8_seg yolov8n-seg.q.onnx
download yolov8_seg yolov8s-seg.q.onnx

(
    cd -- "$DEST_ROOT"
    sha256sum -c "$PROJECT_ROOT/assets/MODELS.sha256"
)
