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
    const int inputW = preCfg.imageWidth;
    const int inputH = preCfg.imageHeight;

    // 前处理由各路 GPU OpenCL 前处理线程产出，这里直接用预处理张量(无 CPU 回退)；
    // 缺张量则直接跳过该帧。
    const int origW = frameResult.origWidth  > 0 ? frameResult.origWidth  : inputW;
    const int origH = frameResult.origHeight > 0 ? frameResult.origHeight : inputH;
    if (frameResult.preprocessed.empty()) {
        callback(InferResult{}); return;
    }

    // 推理+取输出包在 try 内：高负载下 ORT/EP/OpenCV 偶发抛 std::runtime_error
    // 等异常，若逃逸到 worker 线程外会触发 std::terminate（曾致 12 路压测崩溃）。
    PostTask task;
    try {
        cv::Mat blob = frameResult.preprocessed;
        float preprocessMs = frameResult.preprocessMs;

        // ── 推理 ────────────────────────────────────────────────
        auto t1 = std::chrono::high_resolution_clock::now();
        std::array<int64_t, 4> inputShape = {1, 3, inputH, inputW};
        auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, blob.ptr<float>(), blob.total(),
            inputShape.data(), inputShape.size());

        const char *inNames[]  = {inputName_.c_str()};
        const char *outNames[] = {outputName_.c_str()};
        std::vector<Ort::Value> outputs =
            session->Run(Ort::RunOptions{nullptr},
                         inNames, &inputTensor, 1,
                         outNames, 1);
        auto t2 = std::chrono::high_resolution_clock::now();
        float inferMs = std::chrono::duration<float, std::milli>(t2 - t1).count();

        // ── 取输出，组装后处理任务 ────────────────────────────────
        auto shape        = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const float *data = outputs[0].GetTensorData<float>();
        const int64_t num_out     = shape[1];
        const int64_t num_anchors = shape[2];

        task.tensorData.assign(data, data + num_out * num_anchors);
        task.numOut      = num_out;
        task.numAnchors  = num_anchors;
        task.imgCols     = origW;
        task.imgRows     = origH;
        task.letterboxScale = frameResult.letterboxScale;
        task.letterboxPadX = frameResult.letterboxPadX;
        task.letterboxPadY = frameResult.letterboxPadY;
        task.preprocessMs = preprocessMs;
        task.inferMs     = inferMs;
    } catch (const std::exception &e) {
        LOG_WARN("Inference failed (ch=" + std::to_string(channelId_) +
                 "): " + e.what());
        callback(InferResult{});
        return;
    }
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

      try {
        auto t2 = std::chrono::high_resolution_clock::now();

        const auto &postCfg   = config_.postprocess();
        const int64_t num_anchors = task.numAnchors;
        const int64_t num_out     = task.numOut;
        const int     num_classes = static_cast<int>(num_out - 4);
        const int inputW = config_.preprocess().imageWidth;
        const int inputH = config_.preprocess().imageHeight;
        const float fallbackScaleX = static_cast<float>(task.imgCols) / inputW;
        const float fallbackScaleY = static_cast<float>(task.imgRows) / inputH;
        const bool hasLetterbox = task.letterboxScale > 0.0f;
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
            float x0 = cx - w / 2.f;
            float y0 = cy - h / 2.f;
            float x1 = cx + w / 2.f;
            float y1 = cy + h / 2.f;
            if (hasLetterbox) {
                x0 = (x0 - task.letterboxPadX) * task.letterboxScale;
                x1 = (x1 - task.letterboxPadX) * task.letterboxScale;
                y0 = (y0 - task.letterboxPadY) * task.letterboxScale;
                y1 = (y1 - task.letterboxPadY) * task.letterboxScale;
            } else {
                x0 *= fallbackScaleX;
                x1 *= fallbackScaleX;
                y0 *= fallbackScaleY;
                y1 *= fallbackScaleY;
            }
            int bx = static_cast<int>(x0);
            int by = static_cast<int>(y0);
            int bw = static_cast<int>(x1 - x0);
            int bh = static_cast<int>(y1 - y0);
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

        task.callback(std::move(result));
      } catch (const std::exception &e) {
        // 后处理(NMS/越界等)异常同样兜底，丢弃该帧结果，绝不崩进程。
        LOG_WARN("Postprocess failed (ch=" + std::to_string(channelId_) +
                 "): " + e.what());
        if (task.callback) task.callback(InferResult{});
      }
    }
}
