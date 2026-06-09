#include "inference_worker.h"
#include "utils/logger.h"
#include <chrono>
#include <opencv2/dnn.hpp>

InferenceWorker::InferenceWorker(int channelId, const Config &config,
                                 const std::string &inputName,
                                 const std::string &outputName)
    : channelId_(channelId)
    , config_(config)
    , inputName_(inputName)
    , outputName_(outputName)
    , postRunning_(true)
    , postThread_(&InferenceWorker::postLoop, this)
{
}

InferenceWorker::~InferenceWorker()
{
    {
        std::lock_guard<std::mutex> lk(postMutex_);
        postRunning_ = false;
    }
    postCv_.notify_all();
    if (postThread_.joinable()) postThread_.join();
}

void InferenceWorker::submitInfer(const std::shared_ptr<Ort::Session> &session,
                                  const Pipeline::FrameResult &frameResult,
                                  ResultCallback callback)
{
    // Skip frame logic
    if (config_.inference().skipFrames > 0) {
        skipCounter_++;
        if (skipCounter_ <= config_.inference().skipFrames) {
            callback(InferResult{});
            return;
        }
        skipCounter_ = 0;
    }

    if (!session) { callback(InferResult{}); return; }

    const auto &preCfg = config_.preprocess();
    const int imgsz = preCfg.imageWidth;
    const cv::Mat &img = frameResult.frame;

    // ── 预处理 ──────────────────────────────────────────────
    auto t0 = std::chrono::high_resolution_clock::now();
    cv::Mat blob;
    cv::dnn::blobFromImage(img, blob, 1.0 / 255.0,
                           cv::Size(imgsz, imgsz),
                           cv::Scalar(), true, false);
    auto t1 = std::chrono::high_resolution_clock::now();
    float preprocessMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

    // ── 推理 ────────────────────────────────────────────────
    std::array<int64_t, 4> inputShape = {1, 3, imgsz, imgsz};
    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto inputTensor = Ort::Value::CreateTensor<float>(
        memInfo, blob.ptr<float>(), blob.total(),
        inputShape.data(), inputShape.size());

    const char *inNames[]  = {inputName_.c_str()};
    const char *outNames[] = {outputName_.c_str()};
    std::vector<Ort::Value> outputs;
    outputs = session->Run(Ort::RunOptions{nullptr},
                           inNames, &inputTensor, 1,
                           outNames, 1);
    auto t2 = std::chrono::high_resolution_clock::now();
    float inferMs = std::chrono::duration<float, std::milli>(t2 - t1).count();

    if (hasLastInfer_) {
        float intervalMs = std::chrono::duration<float, std::milli>(t2 - lastInferTime_).count();
        printf("@@@@@[ch=%d] InferInterval=%.1fms\n", channelId_, intervalMs);
    }
    lastInferTime_ = t2;
    hasLastInfer_ = true;

    // ── 投递后处理任务 ────────────────────────────────────────
    auto shape        = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    const float *data = outputs[0].GetTensorData<float>();
    const int64_t num_out     = shape[1];
    const int64_t num_anchors = shape[2];

    PostTask task;
    task.tensorData.assign(data, data + num_out * num_anchors);
    task.numOut      = num_out;
    task.numAnchors  = num_anchors;
    task.imgCols     = img.cols;
    task.imgRows     = img.rows;
    task.preprocessMs = preprocessMs;
    task.inferMs     = inferMs;
    task.callback    = std::move(callback);

    {
        std::lock_guard<std::mutex> lk(postMutex_);
        postQueue_.push(std::move(task));
    }
    postCv_.notify_one();
}

void InferenceWorker::postLoop()
{
    while (true) {
        PostTask task;
        {
            std::unique_lock<std::mutex> lk(postMutex_);
            postCv_.wait(lk, [this] { return !postQueue_.empty() || !postRunning_; });
            if (!postRunning_ && postQueue_.empty()) break;
            task = std::move(postQueue_.front());
            postQueue_.pop();
        }

        auto t2 = std::chrono::high_resolution_clock::now();

        const auto &postCfg   = config_.postprocess();
        const int64_t num_anchors = task.numAnchors;
        const int64_t num_out     = task.numOut;
        const int     num_classes = static_cast<int>(num_out - 4);
        const int imgsz = config_.preprocess().imageWidth;
        const float scaleX = static_cast<float>(task.imgCols) / imgsz;
        const float scaleY = static_cast<float>(task.imgRows) / imgsz;
        const float *data = task.tensorData.data();

        std::vector<cv::Rect> cvBoxes;
        std::vector<float>    cvScores;
        std::vector<int>      cvClassIds;

        for (int64_t a = 0; a < num_anchors; ++a) {
            float best = -1.f;
            int cls = -1;
            if (postCfg.classFilter.empty()) {
                for (int c = 0; c < num_classes; ++c) {
                    float s = data[(4 + c) * num_anchors + a];
                    if (s > best) { best = s; cls = c; }
                }
            } else {
                for (int f : postCfg.classFilter) {
                    float s = data[(4 + f) * num_anchors + a];
                    if (s > best) { best = s; cls = f; }
                }
            }
            if (best < config_.model().confThreshold) continue;
            float cx = data[0 * num_anchors + a], cy = data[1 * num_anchors + a];
            float w  = data[2 * num_anchors + a], h  = data[3 * num_anchors + a];
            int bx = static_cast<int>((cx - w / 2.f) * scaleX);
            int by = static_cast<int>((cy - h / 2.f) * scaleY);
            int bw = static_cast<int>(w * scaleX);
            int bh = static_cast<int>(h * scaleY);
            if (bw < postCfg.minBoxSize || bh < postCfg.minBoxSize) continue;
            cvBoxes.emplace_back(bx, by, bw, bh);
            cvScores.push_back(best);
            cvClassIds.push_back(cls);
        }

        std::vector<int> indices;
        if (!cvBoxes.empty())
            cv::dnn::NMSBoxes(cvBoxes, cvScores, config_.model().confThreshold,
                              config_.model().iouThreshold, indices);

        InferResult result;
        result.preprocessMs = task.preprocessMs;
        result.inferMs      = task.inferMs;
        for (int idx : indices) {
            const auto &r = cvBoxes[idx];
            Pipeline::DetectionResult det;
            det.x1      = static_cast<float>(std::max(0, r.x));
            det.y1      = static_cast<float>(std::max(0, r.y));
            det.x2      = static_cast<float>(std::min(task.imgCols, r.x + r.width));
            det.y2      = static_cast<float>(std::min(task.imgRows, r.y + r.height));
            det.score   = cvScores[idx];
            det.classId = cvClassIds[idx];
            result.detections.push_back(det);
            if (static_cast<int>(result.detections.size()) >= postCfg.maxDetections) break;
        }

        auto t3 = std::chrono::high_resolution_clock::now();
        result.postprocessMs = std::chrono::duration<float, std::milli>(t3 - t2).count();
        result.totalMs = result.preprocessMs + result.inferMs + result.postprocessMs;
        printf("@@@@@[ch=%d] Detections=%zu Pre=%.1fms Infer=%.1fms Post=%.1fms Total=%.1fms\n",
               channelId_, result.detections.size(),
               result.preprocessMs, result.inferMs, result.postprocessMs, result.totalMs);

        task.callback(std::move(result));
    }
}
