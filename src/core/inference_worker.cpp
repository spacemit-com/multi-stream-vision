#include "inference_worker.h"
#include "utils/logger.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace {

bool classAllowed(int classId, const std::vector<int> &filter)
{
    return filter.empty() ||
           std::find(filter.begin(), filter.end(), classId) != filter.end();
}

float sigmoid(float value)
{
    return 1.0f / (1.0f + std::exp(-value));
}

std::vector<int> classAwareNms(const std::vector<cv::Rect2d> &boxes,
                               const std::vector<float> &scores,
                               const std::vector<int> &classIds,
                               float scoreThreshold, float iouThreshold)
{
    std::map<int, std::vector<int>> byClass;
    for (int i = 0; i < static_cast<int>(classIds.size()); ++i) {
        byClass[classIds[static_cast<size_t>(i)]].push_back(i);
    }

    std::vector<int> kept;
    for (const auto &entry : byClass) {
        std::vector<cv::Rect2d> classBoxes;
        std::vector<float> classScores;
        classBoxes.reserve(entry.second.size());
        classScores.reserve(entry.second.size());
        for (int globalIndex : entry.second) {
            classBoxes.push_back(boxes[static_cast<size_t>(globalIndex)]);
            classScores.push_back(scores[static_cast<size_t>(globalIndex)]);
        }

        std::vector<int> classKept;
        cv::dnn::NMSBoxes(classBoxes, classScores, scoreThreshold,
                          iouThreshold, classKept);
        for (int localIndex : classKept) {
            kept.push_back(entry.second[static_cast<size_t>(localIndex)]);
        }
    }
    std::sort(kept.begin(), kept.end(), [&scores](int lhs, int rhs) {
        return scores[static_cast<size_t>(lhs)] > scores[static_cast<size_t>(rhs)];
    });
    return kept;
}

} // namespace

InferenceWorker::InferenceWorker(
    int channelId, const Config &config,
    const std::string &inputName,
    const std::vector<std::string> &outputNames,
    const std::vector<std::vector<int64_t>> &outputShapes)
    : channelId_(channelId)
    , config_(config)
    , inputName_(inputName)
    , outputNames_(outputNames)
    , outputShapes_(outputShapes)
    , postRunning_(true)
    , postThread_(&InferenceWorker::postLoop, this)
{
    // Keep the zero-copy-style reusable output pool for fixed, single-output
    // models. Multi-output DFL heads use ORT-owned buffers because every branch
    // has a different shape.
    if (outputNames_.size() != 1 || outputShapes_.size() != 1 ||
        outputShapes_[0].empty()) {
        return;
    }

    bool fixedOutput = true;
    size_t elementCount = 1;
    for (int64_t dim : outputShapes_[0]) {
        if (dim <= 0) {
            fixedOutput = false;
            break;
        }
        elementCount *= static_cast<size_t>(dim);
    }
    if (fixedOutput) {
        outputElementCount_ = elementCount;
        outputSlots_.resize(4);
        for (auto &slot : outputSlots_) {
            slot.data.resize(outputElementCount_);
        }
    }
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
    if (!session || outputNames_.empty()) {
        callback(InferResult{});
        return;
    }

    const auto &preCfg = config_.preprocess();
    const int inputW = preCfg.imageWidth;
    const int inputH = preCfg.imageHeight;
    const int origW = frameResult.origWidth > 0 ? frameResult.origWidth : inputW;
    const int origH = frameResult.origHeight > 0 ? frameResult.origHeight : inputH;
    if (frameResult.preprocessed.empty()) {
        callback(InferResult{});
        return;
    }

    PostTask task;
    task.decodeQueueMs = frameResult.decodeQueueMs;
    task.preprocessWaitMs = frameResult.preprocessWaitMs;
    task.inferQueueMs = frameResult.inferQueueMs;
    task.sessionIdleMs = frameResult.sessionIdleMs;
    task.runActive = frameResult.runActive;
    try {
        cv::Mat blob = frameResult.preprocessed;
        const float preprocessMs = frameResult.preprocessMs;

        auto t1 = std::chrono::high_resolution_clock::now();
        std::array<int64_t, 4> inputShape = {1, 3, inputH, inputW};
        auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto inputTensor = Ort::Value::CreateTensor<float>(
            memInfo, blob.ptr<float>(), blob.total(),
            inputShape.data(), inputShape.size());

        const char *inNames[] = {inputName_.c_str()};
        std::vector<const char *> outNames;
        outNames.reserve(outputNames_.size());
        for (const auto &name : outputNames_) outNames.push_back(name.c_str());

        int outputSlotIdx = -1;
        OutputSlot *outputSlot = nullptr;
        if (outputElementCount_ > 0) {
            std::lock_guard<std::mutex> lk(outputMutex_);
            for (int i = 0; i < static_cast<int>(outputSlots_.size()); ++i) {
                if (!outputSlots_[static_cast<size_t>(i)].inUse) {
                    outputSlots_[static_cast<size_t>(i)].inUse = true;
                    outputSlotIdx = i;
                    outputSlot = &outputSlots_[static_cast<size_t>(i)];
                    break;
                }
            }
        }

        auto tRunStart = std::chrono::high_resolution_clock::now();
        std::vector<Ort::Value> outputs;
        if (outputSlot) {
            const auto &shape = outputShapes_[0];
            auto outputTensor = Ort::Value::CreateTensor<float>(
                memInfo, outputSlot->data.data(), outputSlot->data.size(),
                shape.data(), shape.size());
            tRunStart = std::chrono::high_resolution_clock::now();
            try {
                session->Run(Ort::RunOptions{nullptr},
                             inNames, &inputTensor, 1,
                             outNames.data(), &outputTensor, 1);
            } catch (...) {
                std::lock_guard<std::mutex> lk(outputMutex_);
                outputSlots_[static_cast<size_t>(outputSlotIdx)].inUse = false;
                throw;
            }
        } else {
            tRunStart = std::chrono::high_resolution_clock::now();
            outputs = session->Run(Ort::RunOptions{nullptr},
                                   inNames, &inputTensor, 1,
                                   outNames.data(), outNames.size());
        }
        auto t2 = std::chrono::high_resolution_clock::now();

        if (outputSlot) {
            task.outputData = outputSlot->data.data();
            task.outputShape = outputShapes_[0];
            task.outputGuard = std::shared_ptr<void>(
                outputSlot->data.data(),
                [this, outputSlotIdx](void *) {
                    std::lock_guard<std::mutex> lk(outputMutex_);
                    outputSlots_[static_cast<size_t>(outputSlotIdx)].inUse = false;
                });
        } else {
            task.outputs = std::move(outputs);
        }

        task.outputCopyMs = 0.0f;
        task.imgCols = origW;
        task.imgRows = origH;
        task.letterboxScale = frameResult.letterboxScale;
        task.letterboxPadX = frameResult.letterboxPadX;
        task.letterboxPadY = frameResult.letterboxPadY;
        task.preprocessMs = preprocessMs;
        task.inferMs = std::chrono::duration<float, std::milli>(t2 - t1).count();
        task.ortSetupMs =
            std::chrono::duration<float, std::milli>(tRunStart - t1).count();
        task.ortRunMs =
            std::chrono::duration<float, std::milli>(t2 - tRunStart).count();
    } catch (const std::exception &e) {
        LOG_WARN("Inference failed (ch=" + std::to_string(channelId_) +
                 "): " + e.what());
        callback(InferResult{});
        return;
    }
    task.callback = std::move(callback);

    PostTask droppedTask;
    bool dropped = false;
    {
        std::lock_guard<std::mutex> lk(postMutex_);
        // Keep only the newest waiting frame. This bounds retained ORT outputs;
        // a 13-output segmentation frame is roughly 9 MiB before postprocess.
        if (!postQueue_.empty()) {
            droppedTask = std::move(postQueue_.front());
            postQueue_.pop();
            dropped = true;
        }
        postQueue_.push(std::move(task));
    }
    if (dropped && droppedTask.callback) {
        droppedTask.callback(InferResult{});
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
            const auto &postCfg = config_.postprocess();
            const auto &modelCfg = config_.model();
            const int inputW = config_.preprocess().imageWidth;
            const int inputH = config_.preprocess().imageHeight;

            std::vector<const float *> outputData;
            std::vector<std::vector<int64_t>> outputShapes;
            if (!task.outputs.empty()) {
                outputData.reserve(task.outputs.size());
                outputShapes.reserve(task.outputs.size());
                for (auto &output : task.outputs) {
                    outputData.push_back(output.GetTensorData<float>());
                    auto info = output.GetTensorTypeAndShapeInfo();
                    outputShapes.push_back(info.GetShape());
                }
            } else {
                outputData.push_back(task.outputData);
                outputShapes.push_back(task.outputShape);
            }
            if (outputData.empty() || outputData[0] == nullptr) {
                throw std::runtime_error("model returned no tensor data");
            }

            std::vector<cv::Rect2d> boxes;
            std::vector<float> scores;
            std::vector<int> classIds;
            std::vector<std::vector<Pipeline::Keypoint>> candidateKeypoints;
            std::vector<std::vector<float>> candidateMaskCoefficients;
            boxes.reserve(512);
            scores.reserve(512);
            classIds.reserve(512);

            const std::string &modelId = modelCfg.id;
            const bool isPose = modelId.find("-pose") != std::string::npos;
            const bool isSeg = modelId.find("-seg") != std::string::npos;
            const bool isFace = modelId == "yolov5n-face" ||
                                modelId == "yolov5-face";
            const bool isGesture = modelId == "yolov5-gesture";
            const bool ignoreClassFilter = isGesture;

            auto mapPointToOriginal = [&](float x, float y) {
                if (config_.preprocess().letterbox && task.letterboxScale > 0.0f) {
                    x = (x - task.letterboxPadX) * task.letterboxScale;
                    y = (y - task.letterboxPadY) * task.letterboxScale;
                } else {
                    x *= static_cast<float>(task.imgCols) / inputW;
                    y *= static_cast<float>(task.imgRows) / inputH;
                }
                return cv::Point2f(
                    std::clamp(x, 0.0f, static_cast<float>(task.imgCols)),
                    std::clamp(y, 0.0f, static_cast<float>(task.imgRows)));
            };

            auto mapBoxToOriginal = [&](float x1, float y1, float x2, float y2,
                                        float score, int classId) -> bool {
                if (!ignoreClassFilter &&
                    !classAllowed(classId, postCfg.classFilter)) return false;
                const cv::Point2f topLeft = mapPointToOriginal(x1, y1);
                const cv::Point2f bottomRight = mapPointToOriginal(x2, y2);
                x1 = topLeft.x;
                y1 = topLeft.y;
                x2 = bottomRight.x;
                y2 = bottomRight.y;
                x1 = std::clamp(x1, 0.0f, static_cast<float>(task.imgCols));
                y1 = std::clamp(y1, 0.0f, static_cast<float>(task.imgRows));
                x2 = std::clamp(x2, 0.0f, static_cast<float>(task.imgCols));
                y2 = std::clamp(y2, 0.0f, static_cast<float>(task.imgRows));
                const float width = x2 - x1;
                const float height = y2 - y1;
                if (width < postCfg.minBoxSize || height < postCfg.minBoxSize) return false;
                boxes.emplace_back(x1, y1, width, height);
                scores.push_back(score);
                classIds.push_back(classId);
                return true;
            };

            const bool isSegDfl = isSeg && outputData.size() == 13;
            const bool isDfl = !isSeg && !isFace && !isGesture &&
                               outputData.size() >= 3 &&
                               outputData.size() % 3 == 0;
            const auto &firstShape = outputShapes[0];
            const bool isEndToEnd = outputData.size() == 1 &&
                                    firstShape.size() >= 2 &&
                                    firstShape.back() == 6;

            if (isFace) {
                static constexpr float kAnchors[3][3][2] = {
                    {{4.0f, 5.0f}, {8.0f, 10.0f}, {13.0f, 16.0f}},
                    {{23.0f, 29.0f}, {43.0f, 55.0f}, {73.0f, 105.0f}},
                    {{146.0f, 217.0f}, {231.0f, 300.0f}, {335.0f, 433.0f}}
                };
                constexpr int kFaceFeatures = 16;
                if (outputData.size() != 3 || outputShapes.size() != 3) {
                    throw std::runtime_error("YOLOv5-Face expected three detection heads");
                }
                for (size_t branch = 0; branch < outputData.size(); ++branch) {
                    const auto &shape = outputShapes[branch];
                    if (shape.size() != 5 || shape[0] != 1 || shape[1] != 3 ||
                        shape[2] <= 0 || shape[3] <= 0 ||
                        shape[4] != kFaceFeatures) {
                        throw std::runtime_error("unexpected YOLOv5-Face output layout");
                    }
                    const int gridH = static_cast<int>(shape[2]);
                    const int gridW = static_cast<int>(shape[3]);
                    const float strideX = static_cast<float>(inputW) / gridW;
                    const float strideY = static_cast<float>(inputH) / gridH;
                    const float *data = outputData[branch];
                    for (int anchor = 0; anchor < 3; ++anchor) {
                        for (int gridY = 0; gridY < gridH; ++gridY) {
                            for (int gridX = 0; gridX < gridW; ++gridX) {
                                const size_t offset =
                                    (((static_cast<size_t>(anchor) * gridH + gridY) *
                                      gridW + gridX) * kFaceFeatures);
                                const float objectness = sigmoid(data[offset + 4]);
                                const float score = objectness * sigmoid(data[offset + 15]);
                                if (score < modelCfg.confThreshold) continue;
                                const float centerX =
                                    (sigmoid(data[offset]) * 2.0f - 0.5f + gridX) *
                                    strideX;
                                const float centerY =
                                    (sigmoid(data[offset + 1]) * 2.0f - 0.5f + gridY) *
                                    strideY;
                                const float widthScale = sigmoid(data[offset + 2]) * 2.0f;
                                const float heightScale = sigmoid(data[offset + 3]) * 2.0f;
                                const float width = widthScale * widthScale *
                                    kAnchors[branch][anchor][0];
                                const float height = heightScale * heightScale *
                                    kAnchors[branch][anchor][1];
                                mapBoxToOriginal(centerX - width * 0.5f,
                                                 centerY - height * 0.5f,
                                                 centerX + width * 0.5f,
                                                 centerY + height * 0.5f,
                                                 score, 0);
                            }
                        }
                    }
                }
            } else if (isGesture) {
                if (firstShape.size() != 3 || firstShape[0] != 1 ||
                    firstShape[1] <= 0 || firstShape[2] != 24) {
                    throw std::runtime_error("unexpected YOLOv5-Gesture output layout");
                }
                const int64_t anchors = firstShape[1];
                constexpr int kFeatures = 24;
                constexpr int kClassCount = kFeatures - 5;
                const float *data = outputData[0];
                for (int64_t anchor = 0; anchor < anchors; ++anchor) {
                    const float *row = data + anchor * kFeatures;
                    const float objectness = row[4];
                    if (objectness < modelCfg.confThreshold) continue;
                    float bestScore = -1.0f;
                    int bestClass = -1;
                    for (int classId = 0; classId < kClassCount; ++classId) {
                        const float score = objectness * row[5 + classId];
                        if (score > bestScore) {
                            bestScore = score;
                            bestClass = classId;
                        }
                    }
                    if (bestClass < 0 || bestScore < modelCfg.confThreshold) continue;
                    const float centerX = row[0];
                    const float centerY = row[1];
                    const float width = row[2];
                    const float height = row[3];
                    mapBoxToOriginal(centerX - width * 0.5f,
                                     centerY - height * 0.5f,
                                     centerX + width * 0.5f,
                                     centerY + height * 0.5f,
                                     bestScore, bestClass);
                }
            } else if (isDfl || isSegDfl) {
                constexpr int kTensorsPerBranch = 3;
                constexpr int kDflBins = 16;
                const size_t branchCount = isSegDfl ? 3 :
                    outputData.size() / kTensorsPerBranch;
                for (size_t branch = 0; branch < branchCount; ++branch) {
                    const size_t base = branch * kTensorsPerBranch;
                    const auto &boxShape = outputShapes[base];
                    const auto &scoreShape = outputShapes[base + 1];
                    if (boxShape.size() != 4 || scoreShape.size() != 4 ||
                        boxShape[1] != 4 * kDflBins ||
                        boxShape[2] <= 0 || boxShape[3] <= 0 ||
                        scoreShape[1] <= 0) {
                        throw std::runtime_error("unexpected multi-output DFL tensor shape");
                    }
                    const int gridH = static_cast<int>(boxShape[2]);
                    const int gridW = static_cast<int>(boxShape[3]);
                    const int anchors = gridH * gridW;
                    const int numClasses = static_cast<int>(scoreShape[1]);
                    const float strideX = static_cast<float>(inputW) / gridW;
                    const float strideY = static_cast<float>(inputH) / gridH;
                    const float *boxData = outputData[base];
                    const float *scoreData = outputData[base + 1];
                    const float *scoreSum = outputData[base + 2];

                    for (int anchor = 0; anchor < anchors; ++anchor) {
                        if (scoreSum[anchor] < modelCfg.confThreshold) continue;
                        float bestScore = -1.0f;
                        int bestClass = -1;
                        for (int classId = 0; classId < numClasses; ++classId) {
                            if (!classAllowed(classId, postCfg.classFilter)) continue;
                            const float score = scoreData[classId * anchors + anchor];
                            if (score > bestScore) {
                                bestScore = score;
                                bestClass = classId;
                            }
                        }
                        if (bestClass < 0 || bestScore < modelCfg.confThreshold) continue;

                        float distance[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int coord = 0; coord < 4; ++coord) {
                            const size_t coordBase =
                                static_cast<size_t>(coord * kDflBins * anchors + anchor);
                            float maxLogit = boxData[coordBase];
                            for (int bin = 1; bin < kDflBins; ++bin) {
                                maxLogit = std::max(
                                    maxLogit,
                                    boxData[coordBase + static_cast<size_t>(bin * anchors)]);
                            }
                            float expSum = 0.0f;
                            float weightedSum = 0.0f;
                            for (int bin = 0; bin < kDflBins; ++bin) {
                                const float value = std::exp(
                                    boxData[coordBase + static_cast<size_t>(bin * anchors)] -
                                    maxLogit);
                                expSum += value;
                                weightedSum += value * bin;
                            }
                            distance[coord] = weightedSum / expSum;
                        }

                        const int gridY = anchor / gridW;
                        const int gridX = anchor % gridW;
                        const float centerX = (gridX + 0.5f) * strideX;
                        const float centerY = (gridY + 0.5f) * strideY;
                        const bool added = mapBoxToOriginal(
                            centerX - distance[0] * strideX,
                            centerY - distance[1] * strideY,
                            centerX + distance[2] * strideX,
                            centerY + distance[3] * strideY,
                            bestScore, bestClass);
                        if (added && isSegDfl) {
                            const float *coeffData = outputData[9 + branch];
                            constexpr int kMaskChannels = 32;
                            std::vector<float> coefficients(kMaskChannels);
                            for (int channel = 0; channel < kMaskChannels; ++channel) {
                                coefficients[static_cast<size_t>(channel)] =
                                    coeffData[channel * anchors + anchor];
                            }
                            candidateMaskCoefficients.push_back(
                                std::move(coefficients));
                        }
                    }
                }
            } else if (isPose) {
                if (outputData.size() != 1 || firstShape.size() != 3) {
                    throw std::runtime_error("unexpected YOLOv8-Pose output layout");
                }
                const int64_t dimA = firstShape[1];
                const int64_t dimB = firstShape[2];
                const bool channelsFirst = dimA < dimB;
                const int64_t features = channelsFirst ? dimA : dimB;
                const int64_t anchors = channelsFirst ? dimB : dimA;
                constexpr int kPoseFeatures = 56;
                constexpr int kKeypointCount = 17;
                if (features != kPoseFeatures) {
                    throw std::runtime_error("YOLOv8-Pose expected 56 features");
                }
                const float *data = outputData[0];
                auto valueAt = [&](int64_t anchor, int64_t feature) {
                    return channelsFirst
                               ? data[feature * anchors + anchor]
                               : data[anchor * features + feature];
                };

                for (int64_t anchor = 0; anchor < anchors; ++anchor) {
                    const float score = valueAt(anchor, 4);
                    if (score < modelCfg.confThreshold) continue;

                    std::vector<Pipeline::Keypoint> keypoints;
                    keypoints.reserve(kKeypointCount);
                    int visibleCount = 0;
                    for (int keypointIndex = 0;
                         keypointIndex < kKeypointCount; ++keypointIndex) {
                        const int feature = 5 + keypointIndex * 3;
                        const cv::Point2f point = mapPointToOriginal(
                            valueAt(anchor, feature),
                            valueAt(anchor, feature + 1));
                        const float keypointScore = valueAt(anchor, feature + 2);
                        keypoints.push_back(
                            Pipeline::Keypoint{point.x, point.y, keypointScore});
                        if (keypointScore >= postCfg.keypointThreshold) {
                            ++visibleCount;
                        }
                    }
                    if (visibleCount < 3) continue;

                    const float cx = valueAt(anchor, 0);
                    const float cy = valueAt(anchor, 1);
                    const float width = valueAt(anchor, 2);
                    const float height = valueAt(anchor, 3);
                    if (mapBoxToOriginal(cx - width * 0.5f,
                                         cy - height * 0.5f,
                                         cx + width * 0.5f,
                                         cy + height * 0.5f,
                                         score, 0)) {
                        candidateKeypoints.push_back(std::move(keypoints));
                    }
                }
            } else if (isEndToEnd) {
                const int64_t anchors = firstShape[firstShape.size() - 2];
                const float *data = outputData[0];
                for (int64_t anchor = 0; anchor < anchors; ++anchor) {
                    const float *row = data + anchor * 6;
                    const float score = row[4];
                    if (score < modelCfg.confThreshold) continue;
                    const int classId = std::max(0, static_cast<int>(std::round(row[5])));
                    mapBoxToOriginal(row[0], row[1], row[2], row[3], score, classId);
                }
            } else {
                if (outputData.size() != 1 ||
                    (firstShape.size() != 2 && firstShape.size() != 3)) {
                    throw std::runtime_error("unsupported YOLO output layout");
                }
                const int offset = firstShape.size() == 3 ? 1 : 0;
                const int64_t dimA = firstShape[static_cast<size_t>(offset)];
                const int64_t dimB = firstShape[static_cast<size_t>(offset + 1)];
                if (dimA <= 4 || dimB <= 4 || dimA == dimB) {
                    throw std::runtime_error("ambiguous decoded YOLO output shape");
                }
                const bool channelsFirst = dimA < dimB;
                const int64_t features = channelsFirst ? dimA : dimB;
                const int64_t anchors = channelsFirst ? dimB : dimA;
                const int numClasses = static_cast<int>(features - 4);
                const float *data = outputData[0];
                auto valueAt = [&](int64_t anchor, int64_t feature) {
                    return channelsFirst
                               ? data[feature * anchors + anchor]
                               : data[anchor * features + feature];
                };

                for (int64_t anchor = 0; anchor < anchors; ++anchor) {
                    float bestScore = -1.0f;
                    int bestClass = -1;
                    for (int classId = 0; classId < numClasses; ++classId) {
                        if (!classAllowed(classId, postCfg.classFilter)) continue;
                        const float score = valueAt(anchor, 4 + classId);
                        if (score > bestScore) {
                            bestScore = score;
                            bestClass = classId;
                        }
                    }
                    if (bestClass < 0 || bestScore < modelCfg.confThreshold) continue;
                    const float cx = valueAt(anchor, 0);
                    const float cy = valueAt(anchor, 1);
                    const float width = valueAt(anchor, 2);
                    const float height = valueAt(anchor, 3);
                    mapBoxToOriginal(cx - width * 0.5f, cy - height * 0.5f,
                                     cx + width * 0.5f, cy + height * 0.5f,
                                     bestScore, bestClass);
                }
            }

            InferResult result;
            result.decodeQueueMs = task.decodeQueueMs;
            result.preprocessWaitMs = task.preprocessWaitMs;
            result.preprocessMs = task.preprocessMs;
            result.inferQueueMs = task.inferQueueMs;
            result.sessionIdleMs = task.sessionIdleMs;
            result.runActive = task.runActive;
            result.inferMs = task.inferMs;
            result.ortSetupMs = task.ortSetupMs;
            result.ortRunMs = task.ortRunMs;
            result.outputCopyMs = task.outputCopyMs;

            std::vector<int> kept;
            if (isEndToEnd) {
                kept.resize(boxes.size());
                for (int i = 0; i < static_cast<int>(kept.size()); ++i) kept[i] = i;
                std::sort(kept.begin(), kept.end(), [&scores](int lhs, int rhs) {
                    return scores[static_cast<size_t>(lhs)] >
                           scores[static_cast<size_t>(rhs)];
                });
            } else {
                kept = classAwareNms(boxes, scores, classIds,
                                     modelCfg.confThreshold,
                                     modelCfg.iouThreshold);
            }

            auto buildMaskContours = [&](int candidateIndex) {
                std::vector<std::vector<cv::Point2f>> resultContours;
                if (!isSegDfl || outputShapes.size() < 13 ||
                    candidateIndex < 0 ||
                    candidateIndex >= static_cast<int>(candidateMaskCoefficients.size())) {
                    return resultContours;
                }
                const auto &protoShape = outputShapes[12];
                if (protoShape.size() != 4 || protoShape[1] != 32 ||
                    protoShape[2] <= 0 || protoShape[3] <= 0) {
                    throw std::runtime_error("unexpected YOLOv8-Seg prototype shape");
                }

                const int protoChannels = static_cast<int>(protoShape[1]);
                const int protoH = static_cast<int>(protoShape[2]);
                const int protoW = static_cast<int>(protoShape[3]);
                const int protoPlane = protoH * protoW;
                const float *proto = outputData[12];
                const auto &coefficients =
                    candidateMaskCoefficients[static_cast<size_t>(candidateIndex)];
                const auto &box = boxes[static_cast<size_t>(candidateIndex)];

                auto originalToModel = [&](float x, float y) {
                    if (config_.preprocess().letterbox &&
                        task.letterboxScale > 0.0f) {
                        return cv::Point2f(
                            x / task.letterboxScale + task.letterboxPadX,
                            y / task.letterboxScale + task.letterboxPadY);
                    }
                    return cv::Point2f(
                        x * inputW / static_cast<float>(task.imgCols),
                        y * inputH / static_cast<float>(task.imgRows));
                };

                const cv::Point2f modelTopLeft =
                    originalToModel(static_cast<float>(box.x),
                                    static_cast<float>(box.y));
                const cv::Point2f modelBottomRight =
                    originalToModel(static_cast<float>(box.x + box.width),
                                    static_cast<float>(box.y + box.height));
                int protoX1 = static_cast<int>(std::floor(
                    modelTopLeft.x * protoW / inputW));
                int protoY1 = static_cast<int>(std::floor(
                    modelTopLeft.y * protoH / inputH));
                int protoX2 = static_cast<int>(std::ceil(
                    modelBottomRight.x * protoW / inputW));
                int protoY2 = static_cast<int>(std::ceil(
                    modelBottomRight.y * protoH / inputH));
                protoX1 = std::clamp(protoX1, 0, protoW - 1);
                protoY1 = std::clamp(protoY1, 0, protoH - 1);
                protoX2 = std::clamp(protoX2, protoX1 + 1, protoW);
                protoY2 = std::clamp(protoY2, protoY1 + 1, protoH);

                cv::Mat binaryMask(protoY2 - protoY1, protoX2 - protoX1,
                                   CV_8U, cv::Scalar(0));
                for (int y = protoY1; y < protoY2; ++y) {
                    auto *maskRow = binaryMask.ptr<uint8_t>(y - protoY1);
                    for (int x = protoX1; x < protoX2; ++x) {
                        const int pixel = y * protoW + x;
                        float logit = 0.0f;
                        for (int channel = 0; channel < protoChannels; ++channel) {
                            logit += coefficients[static_cast<size_t>(channel)] *
                                     proto[channel * protoPlane + pixel];
                        }
                        if (logit > 0.0f) maskRow[x - protoX1] = 255;
                    }
                }

                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(binaryMask, contours, cv::RETR_EXTERNAL,
                                 cv::CHAIN_APPROX_SIMPLE);
                resultContours.reserve(contours.size());
                for (const auto &contour : contours) {
                    if (contour.size() < 3 || cv::contourArea(contour) < 4.0) continue;
                    std::vector<cv::Point> approximated;
                    cv::approxPolyDP(contour, approximated, 1.5, true);
                    if (approximated.size() < 3) continue;

                    std::vector<cv::Point2f> mapped;
                    mapped.reserve(approximated.size());
                    for (const auto &point : approximated) {
                        const float modelX =
                            (point.x + protoX1 + 0.5f) * inputW / protoW;
                        const float modelY =
                            (point.y + protoY1 + 0.5f) * inputH / protoH;
                        mapped.push_back(mapPointToOriginal(modelX, modelY));
                    }
                    resultContours.push_back(std::move(mapped));
                }
                return resultContours;
            };

            for (int index : kept) {
                const auto &box = boxes[static_cast<size_t>(index)];
                Pipeline::DetectionResult detection;
                detection.x1 = static_cast<float>(box.x);
                detection.y1 = static_cast<float>(box.y);
                detection.x2 = static_cast<float>(box.x + box.width);
                detection.y2 = static_cast<float>(box.y + box.height);
                detection.score = scores[static_cast<size_t>(index)];
                detection.classId = classIds[static_cast<size_t>(index)];
                if (isPose && index < static_cast<int>(candidateKeypoints.size())) {
                    detection.keypoints =
                        candidateKeypoints[static_cast<size_t>(index)];
                }
                if (isSegDfl) {
                    detection.maskContours = buildMaskContours(index);
                }
                result.detections.push_back(std::move(detection));
                if (static_cast<int>(result.detections.size()) >=
                    postCfg.maxDetections) {
                    break;
                }
            }

            auto t3 = std::chrono::high_resolution_clock::now();
            result.postprocessMs =
                std::chrono::duration<float, std::milli>(t3 - t2).count();
            result.totalMs = result.decodeQueueMs + result.preprocessWaitMs +
                             result.preprocessMs + result.inferQueueMs +
                             result.inferMs + result.outputCopyMs +
                             result.postprocessMs;
            task.callback(std::move(result));
        } catch (const std::exception &e) {
            LOG_WARN("Postprocess failed (ch=" + std::to_string(channelId_) +
                     "): " + e.what());
            if (task.callback) task.callback(InferResult{});
        }
    }
}
