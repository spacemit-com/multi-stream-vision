#include "model_catalog.h"

const std::vector<ModelSpec> &modelCatalog()
{
    static const std::vector<ModelSpec> catalog = {
        {"yolov8n", "YOLOv8 Nano", "yolov8/yolov8n.q.onnx",
         {"detect"}, PostprocessKind::Decoded},
        {"yolov8s", "YOLOv8 Small", "yolov8/yolov8s.q.onnx",
         {"detect"}, PostprocessKind::Decoded},
        {"yolov8m", "YOLOv8 Medium", "yolov8/yolov8m.q.onnx",
         {"detect"}, PostprocessKind::Decoded},
        {"yolov11n", "YOLOv11 Nano", "yolov11/yolo11n.q.onnx",
         {"detect"}, PostprocessKind::Dfl},
        {"yolov11s", "YOLOv11 Small", "yolov11/yolo11s.q.onnx",
         {"detect"}, PostprocessKind::Dfl},
        {"yolov12n", "YOLOv12 Nano", "yolo12/yolo12n.q.onnx",
         {"detect"}, PostprocessKind::Decoded},
        {"yolo26n", "YOLO26 Nano", "yolo26/yolo26n.q.onnx",
         {"detect"}, PostprocessKind::EndToEnd},
        {"yolov5n", "YOLOv5 Nano", "yolov5/yolov5n.q.onnx",
         {"detect"}, PostprocessKind::Decoded},
        {"yolov5s", "YOLOv5 Small", "yolov5/yolov5s.q.onnx",
         {"detect"}, PostprocessKind::Decoded},
        {"yolov5n-face", "YOLOv5n Face", "yolov5_face/yolov5n-face_cut.q.onnx",
         {"detect", "face"}, PostprocessKind::YoloV5Face},
        {"yolov5-gesture", "YOLOv5 Gesture", "yolov5/yolov5_gesture.q.onnx",
         {"detect", "gesture"}, PostprocessKind::YoloV5Gesture, {0}, false},
        {"yolov8-fire", "YOLOv8 Fire", "yolov8/yolov8_fire.q.onnx",
         {"detect", "fire"}, PostprocessKind::Dfl},
        {"yolov8n-seg", "YOLOv8 Nano Seg", "yolov8_seg/yolov8n-seg.q.onnx",
         {"detect", "seg"}, PostprocessKind::SegDfl},
        {"yolov8s-seg", "YOLOv8 Small Seg", "yolov8_seg/yolov8s-seg.q.onnx",
         {"detect", "seg"}, PostprocessKind::SegDfl},
        {"yolov8n-pose", "YOLOv8 Nano Pose", "yolov8_pose/yolov8n-pose.q.onnx",
         {"detect", "pose"}, PostprocessKind::Pose},
        {"yolov8s-pose", "YOLOv8 Small Pose", "yolov8_pose/yolov8s-pose.q.onnx",
         {"detect", "pose"}, PostprocessKind::Pose},

        // Backward-compatible aliases are accepted by the CLI but hidden from
        // the model selector to avoid duplicate entries.
        {"yolov8-pose", "YOLOv8 Pose", "yolov8_pose/yolov8n-pose.q.onnx",
         {"pose"}, PostprocessKind::Pose, {}, true, false},
        {"yolov8-seg", "YOLOv8 Seg", "yolov8_seg/yolov8n-seg.q.onnx",
         {"seg"}, PostprocessKind::SegDfl, {}, true, false},
        {"yolov5-face", "YOLOv5 Face", "yolov5_face/yolov5n-face_cut.q.onnx",
         {"detect", "face"}, PostprocessKind::YoloV5Face, {}, true, false},
    };
    return catalog;
}

const ModelSpec *findModelSpec(const std::string &id)
{
    for (const auto &spec : modelCatalog()) {
        if (spec.id == id) return &spec;
    }
    return nullptr;
}
