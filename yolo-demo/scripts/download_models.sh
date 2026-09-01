#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
DEST_ROOT=${1:-"$PROJECT_ROOT/assets"}
BASE_URL=https://archive.spacemit.com/spacemit-ai/model_zoo/vision

download() {
    local source_directory=$1
    local filename=$2
    local destination_directory=${3:-$source_directory}
    local destination="$DEST_ROOT/$destination_directory/$filename"
    mkdir -p -- "$(dirname -- "$destination")"
    if [[ ! -s "$destination" ]]; then
        echo "Downloading $source_directory/$filename"
        curl -fL --retry 3 --connect-timeout 10 \
            -o "$destination.part" \
            "$BASE_URL/$source_directory/$filename"
        mv -f -- "$destination.part" "$destination"
    fi
}

verify_models() {
    local manifest=$1
    local expected_hash
    local model_path
    local actual_hash
    local missing=0

    while read -r expected_hash model_path; do
        [[ -z "$expected_hash" || "$expected_hash" == \#* ]] && continue

        if [[ ! -f "$model_path" ]]; then
            echo "$model_path: MISSING"
            missing=1
            continue
        fi

        actual_hash=$(sha256sum -- "$model_path")
        actual_hash=${actual_hash%% *}
        if [[ "$actual_hash" == "$expected_hash" ]]; then
            echo "$model_path: OK"
        else
            echo "$model_path: MODEL UPDATED (SHA-256 changed)"
            echo "  recorded:   $expected_hash"
            echo "  downloaded: $actual_hash"
        fi
    done < "$manifest"

    return "$missing"
}

download yolov11 yolo11n.q.onnx
download yolov11 yolo11s.q.onnx
download yolo12 yolo12n.q.onnx
download yolo26 yolo26n.q.onnx
download yolov5 yolov5n.q.onnx
download yolov5 yolov5s.q.onnx
download yolov5-face yolov5n-face_cut.q.onnx yolov5_face
download yolov5 yolov5_gesture.q.onnx
download yolov8 yolov8_fire.q.onnx
download yolov8_pose yolov8n-pose.q.onnx
download yolov8_pose yolov8s-pose.q.onnx
download yolov8_seg yolov8n-seg.q.onnx
download yolov8_seg yolov8s-seg.q.onnx

(
    cd -- "$DEST_ROOT"
    verify_models "$PROJECT_ROOT/assets/MODELS.sha256"
)
