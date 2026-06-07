#pragma once

#include <string>
#include <vector>
#include <map>
#include "app/config.h"

/**
 * @brief 模型管理器
 *
 * 枚举可用模型、检查本地缓存、支持热切换
 */
class ModelManager {
public:
    struct ModelInfo {
        std::string id;          // e.g., "yolov8n"
        std::string name;        // e.g., "YOLOv8 Nano"
        std::string configPath;  // YAML配置路径
        std::string modelPath;   // ONNX模型路径
        bool downloaded = false; // 是否已下载
        std::vector<std::string> capabilities;  // detect, pose, seg
    };

    explicit ModelManager(const Config &config);
    ~ModelManager() = default;

    bool init();
    bool switchModel(const std::string &modelId);

    std::vector<ModelInfo> availableModels() const;
    const ModelInfo *currentModel() const;
    bool isModelAvailable(const std::string &modelId) const;

private:
    void scanModels();
    bool checkModelExists(const std::string &path) const;
    std::string expandPath(const std::string &path) const;

    const Config &config_;
    std::map<std::string, ModelInfo> models_;
    std::string currentModelId_;
};
