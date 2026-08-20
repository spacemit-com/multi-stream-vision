#pragma once

#include <QObject>
#include <memory>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "core/inference_dispatcher.h"
#include "app/config.h"
#include "core/inference_worker.h"
#include "core/model_manager.h"
#include "core/perf_stats.h"
#include "core/pipeline.h"
#include "core/yuv_frame.h"

class DisplayFrameHandoff;
class PreprocessStage;

class PipelineManager : public QObject {
    Q_OBJECT

public:
    PipelineManager(const Config &config, ModelManager &modelManager, QObject *parent = nullptr);
    ~PipelineManager();

    bool start(int numChannels);
    void stop();
    bool isRunning() const { return running_; }
    void setDisplayEnabled(bool enabled);

signals:
    void displayFrameReady(int channelId, const YuvFrame &frame);
    void displayFramesCleared();
    void detectionsReady(int channelId,
                         const std::vector<Pipeline::DetectionResult> &detections);
    void statsUpdated(int channelId, float fps,
                      int detectionCount, float latencyMs);

private:
    void onFrameProcessed(const Pipeline::FrameResult &result);
    void handleInferResult(int channelId, InferenceWorker::InferResult inferResult);

    const Config &config_;
    ModelManager &modelManager_;
    bool running_ = false;
    bool displayEnabled_ = true;

    std::vector<std::unique_ptr<Pipeline>> pipelines_;
    std::vector<std::unique_ptr<InferenceWorker>> workers_;
    std::unique_ptr<DisplayFrameHandoff> displayHandoff_;
    std::unique_ptr<PreprocessStage> preprocessStage_;
    std::unique_ptr<InferenceDispatcher> inferenceDispatcher_;

    std::vector<std::shared_ptr<Ort::Session>> sessions_;
    std::string inputName_;
    std::vector<std::string> outputNames_;
    std::vector<std::vector<int64_t>> outputShapes_;

    std::vector<ChannelStats> stats_;
};
