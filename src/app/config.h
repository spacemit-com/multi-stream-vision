#pragma once

#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

/**
 * @brief 应用配置，从YAML文件加载
 */
struct PreprocessConfig {
    int imageWidth = 640;
    int imageHeight = 640;
    std::string pixelFormat = "RGB";    // RGB or BGR
    bool normalize = true;
    std::vector<float> mean = {0.0f, 0.0f, 0.0f};
    std::vector<float> std = {1.0f, 1.0f, 1.0f};
    bool letterbox = true;
    std::vector<int> letterboxColor = {114, 114, 114};
};

struct PostprocessConfig {
    std::string nmsType = "standard";   // standard, soft, diou
    int maxDetections = 100;
    int minBoxSize = 10;
    std::vector<int> classFilter;       // empty = all classes
    // Tracker
    bool trackerEnabled = false;
    std::string trackerType = "bytetrack";
    int trackerMaxAge = 30;
    int trackerMinHits = 3;
};

struct ModelConfig {
    std::string id = "yolov8n";
    std::string configDir;
    std::string cacheDir;
    float confThreshold = 0.25f;
    float iouThreshold = 0.45f;
};

struct InferenceConfig {
    int numThreads = 8;
    int numSessions = 4;    // 并行 ORT Session 数量
    int intraThreads = 2;   // 每个 Session 的 SpaceMIT EP 算子内并行线程数
                            // 约束: numSessions * intraThreads <= TCM 块数(8)，否则
                            // EP 的 TcmBufGuard 分配失败抛异常导致进程崩溃
    std::vector<std::string> providers = {"SpaceMITExecutionProvider"};
    int skipFrames = 0;
    int queueSize = 2;
    int inferFps = 0;       // 算法目标帧率(0=每解码帧都推理); <decode_fps 时降频跳帧
};

struct DisplayConfig {
    std::string mode = "video";         // "video" or "stats"
    bool fpsOverlay = true;
    bool drawDetections = true;         // 是否叠加检测框 overlay (false=仅显示视频)
    int bboxThickness = 2;
    int labelFontSize = 14;
    std::string colorPalette = "default";
};

struct PerformanceConfig {
    int decodeFps = 30;
    int displayFps = 25;
    int statsIntervalMs = 1000;
};

struct StreamsConfig {
    int layout = 9;
    std::vector<std::string> sources;

    /// 判断指定源是否为本地文件（非rtsp://协议的视为文件）
    static bool isFileSource(const std::string &source) {
        return source.find("rtsp://") != 0 &&
               source.find("rtmp://") != 0 &&
               source.find("http://") != 0 &&
               source.find("https://") != 0;
    }
};

class Config {
public:
    Config() = default;

    bool load(const std::string &path);
    bool save(const std::string &path) const;

    // Getters
    const StreamsConfig &streams() const { return streams_; }
    const ModelConfig &model() const { return model_; }
    const InferenceConfig &inference() const { return inference_; }
    const PreprocessConfig &preprocess() const { return preprocess_; }
    const PostprocessConfig &postprocess() const { return postprocess_; }
    const DisplayConfig &display() const { return display_; }
    const PerformanceConfig &performance() const { return performance_; }

    // Setters for runtime changes
    void setLayout(int layout) { streams_.layout = layout; }
    void setModelId(const std::string &id) { model_.id = id; }
    void setDisplayMode(const std::string &mode) { display_.mode = mode; }

private:
    StreamsConfig streams_;
    ModelConfig model_;
    InferenceConfig inference_;
    PreprocessConfig preprocess_;
    PostprocessConfig postprocess_;
    DisplayConfig display_;
    PerformanceConfig performance_;
};
