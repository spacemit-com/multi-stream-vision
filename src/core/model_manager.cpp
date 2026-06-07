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
        {"yolov11n", "YOLOv11 Nano", "yolov11/yolov11n.q.onnx", {"detect"}},
        {"yolov11s", "YOLOv11 Small", "yolov11/yolov11s.q.onnx", {"detect"}},
        {"yolov11m", "YOLOv11 Medium", "yolov11/yolov11m.q.onnx", {"detect"}},
        {"yolov8-pose", "YOLOv8 Pose", "yolov8_pose/yolov8n-pose.q.onnx", {"pose"}},
        {"yolov8-seg", "YOLOv8 Seg", "yolov8_seg/yolov8n-seg.q.onnx", {"seg"}},
        {"yolov5-face", "YOLOv5 Face", "yolov5_face/yolov5n-face.q.onnx", {"detect", "face"}},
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

std::vector<ModelManager::ModelInfo> ModelManager::availableModels() const
{
    std::vector<ModelInfo> result;
    for (const auto &[id, info] : models_) {
        result.push_back(info);
    }
    return result;
}

const ModelManager::ModelInfo *ModelManager::currentModel() const
{
    auto it = models_.find(currentModelId_);
    return (it != models_.end()) ? &it->second : nullptr;
}

bool ModelManager::isModelAvailable(const std::string &modelId) const
{
    auto it = models_.find(modelId);
    return it != models_.end() && it->second.downloaded;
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
