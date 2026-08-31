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
    std::string cacheDir = expandPath(config_.model().cacheDir);
    std::string configDir = config_.model().configDir;

    for (const auto &spec : modelCatalog()) {
        ModelInfo info;
        info.id = spec.id;
        info.name = spec.displayName;
        info.configPath = configDir + "/" + spec.id + ".yaml";
        info.modelPath = cacheDir + "/" + spec.modelFile;
        info.downloaded = checkModelExists(info.modelPath);
        info.capabilities = spec.capabilities;
        info.spec = &spec;
        models_[spec.id] = std::move(info);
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
