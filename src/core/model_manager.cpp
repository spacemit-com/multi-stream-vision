#include "model_manager.h"
#include "utils/logger.h"
#include <filesystem>
#include <cstdlib>

namespace fs = std::filesystem;

ModelManager::ModelManager(const Config &config)
    : config_(config)
{
}

bool ModelManager::init()
{
    scanModels();
    currentModelId_ = config_.model().id;

    if (models_.empty()) {
        LOG_ERROR("No models found");
        return false;
    }

    LOG_INFO("ModelManager: " + std::to_string(models_.size()) +
             " models available, current=" + currentModelId_);
    return true;
}

void ModelManager::scanModels()
{
    // Known models (matches ai-sdk gateway KNOWN_MODELS)
    struct KnownModel {
        std::string id, name, modelFile;
        std::vector<std::string> caps;
    };

    std::vector<KnownModel> knownModels = {
        {"yolov8n", "YOLOv8 Nano", "yolov8/yolov8n.q.onnx", {"detect"}},
        {"yolov8s", "YOLOv8 Small", "yolov8/yolov8s.q.onnx", {"detect"}},
        {"yolov8m", "YOLOv8 Medium", "yolov8/yolov8m.q.onnx", {"detect"}},
        {"yolov11n", "YOLOv11 Nano", "yolov11/yolo11n.q.onnx", {"detect"}},
        {"yolov11s", "YOLOv11 Small", "yolov11/yolo11s.q.onnx", {"detect"}},
        {"yolov12n", "YOLOv12 Nano", "yolo12/yolo12n.q.onnx", {"detect"}},
        {"yolo26n", "YOLO26 Nano", "yolo26/yolo26n.q.onnx", {"detect"}},
        {"yolov5n", "YOLOv5 Nano", "yolov5/yolov5n.q.onnx", {"detect"}},
        {"yolov5s", "YOLOv5 Small", "yolov5/yolov5s.q.onnx", {"detect"}},
        {"yolov5n-face", "YOLOv5n Face", "yolov5_face/yolov5n-face_cut.q.onnx", {"detect", "face"}},
        {"yolov5-gesture", "YOLOv5 Gesture", "yolov5/yolov5_gesture.q.onnx", {"detect", "gesture"}},
        {"yolov8-fire", "YOLOv8 Fire", "yolov8/yolov8_fire.q.onnx", {"detect", "fire"}},
        {"yolov8n-seg", "YOLOv8 Nano Seg", "yolov8_seg/yolov8n-seg.q.onnx", {"detect", "seg"}},
        {"yolov8s-seg", "YOLOv8 Small Seg", "yolov8_seg/yolov8s-seg.q.onnx", {"detect", "seg"}},
        {"yolov8n-pose", "YOLOv8 Nano Pose", "yolov8_pose/yolov8n-pose.q.onnx", {"detect", "pose"}},
        {"yolov8s-pose", "YOLOv8 Small Pose", "yolov8_pose/yolov8s-pose.q.onnx", {"detect", "pose"}},
        {"yolov8-pose", "YOLOv8 Pose", "yolov8_pose/yolov8n-pose.q.onnx", {"pose"}},
        {"yolov8-seg", "YOLOv8 Seg", "yolov8_seg/yolov8n-seg.q.onnx", {"seg"}},
        {"yolov5-face", "YOLOv5 Face", "yolov5_face/yolov5n-face_cut.q.onnx", {"detect", "face"}},
    };

    std::string cacheDir = expandPath(config_.model().cacheDir);
    std::string configDir = config_.model().configDir;

    for (const auto &km : knownModels) {
        ModelInfo info;
        info.id = km.id;
        info.name = km.name;
        info.configPath = configDir + "/" + km.id + ".yaml";
        info.modelPath = cacheDir + "/" + km.modelFile;
        info.downloaded = checkModelExists(info.modelPath);
        info.capabilities = km.caps;
        models_[km.id] = info;
    }
}

bool ModelManager::switchModel(const std::string &modelId)
{
    auto it = models_.find(modelId);
    if (it == models_.end()) {
        LOG_ERROR("Unknown model: " + modelId);
        return false;
    }

    if (!it->second.downloaded) {
        LOG_ERROR("Model not downloaded: " + modelId +
                  " (path: " + it->second.modelPath + ")");
        return false;
    }

    currentModelId_ = modelId;
    LOG_INFO("Switched to model: " + modelId);
    return true;
}

const ModelManager::ModelInfo *ModelManager::currentModel() const
{
    auto it = models_.find(currentModelId_);
    return (it != models_.end()) ? &it->second : nullptr;
}

bool ModelManager::checkModelExists(const std::string &path) const
{
    return fs::exists(path);
}

std::string ModelManager::expandPath(const std::string &path) const
{
    if (path.empty()) return path;
    if (path[0] == '~') {
        const char *home = std::getenv("HOME");
        if (home) {
            return std::string(home) + path.substr(1);
        }
    }
    return path;
}
