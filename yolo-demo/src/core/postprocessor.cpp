#include "postprocessor.h"

#include <algorithm>
#include <array>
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

const std::vector<int64_t> &shapeOf(const TensorView &tensor)
{
    if (!tensor.shape) throw std::runtime_error("missing output tensor shape");
    return *tensor.shape;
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
        return scores[static_cast<size_t>(lhs)] >
               scores[static_cast<size_t>(rhs)];
    });
    return kept;
}

struct DecoderState {
    DecoderState(const Config &configValue, bool filterClasses,
                 const PostprocessFrameInfo &frameValue)
        : config(configValue)
        , applyClassFilter(filterClasses)
        , frame(frameValue)
    {
        boxes.reserve(512);
        scores.reserve(512);
        classIds.reserve(512);
    }

    cv::Point2f mapPoint(float x, float y) const
    {
        const auto &preCfg = config.preprocess();
        if (preCfg.letterbox && frame.letterboxScale > 0.0f) {
            x = (x - frame.letterboxPadX) * frame.letterboxScale;
            y = (y - frame.letterboxPadY) * frame.letterboxScale;
        } else {
            x *= static_cast<float>(frame.imageWidth) / preCfg.imageWidth;
            y *= static_cast<float>(frame.imageHeight) / preCfg.imageHeight;
        }
        return cv::Point2f(
            std::clamp(x, 0.0f, static_cast<float>(frame.imageWidth)),
            std::clamp(y, 0.0f, static_cast<float>(frame.imageHeight)));
    }

    bool addBox(float x1, float y1, float x2, float y2,
                float score, int classId)
    {
        const auto &postCfg = config.postprocess();
        if (applyClassFilter &&
            !classAllowed(classId, postCfg.classFilter)) return false;
        const cv::Point2f topLeft = mapPoint(x1, y1);
        const cv::Point2f bottomRight = mapPoint(x2, y2);
        const float width = bottomRight.x - topLeft.x;
        const float height = bottomRight.y - topLeft.y;
        if (width < postCfg.minBoxSize || height < postCfg.minBoxSize) {
            return false;
        }
        boxes.emplace_back(topLeft.x, topLeft.y, width, height);
        scores.push_back(score);
        classIds.push_back(classId);
        return true;
    }

    const Config &config;
    bool applyClassFilter;
    const PostprocessFrameInfo &frame;
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    std::vector<std::vector<Pipeline::Keypoint>> keypoints;
    std::vector<std::array<float, 32>> maskCoefficients;
};

void decodeYoloV5Face(const std::vector<TensorView> &outputs,
                      DecoderState &state)
{
    static constexpr float kAnchors[3][3][2] = {
        {{4.0f, 5.0f}, {8.0f, 10.0f}, {13.0f, 16.0f}},
        {{23.0f, 29.0f}, {43.0f, 55.0f}, {73.0f, 105.0f}},
        {{146.0f, 217.0f}, {231.0f, 300.0f}, {335.0f, 433.0f}}
    };
    constexpr int kFaceFeatures = 16;
    if (outputs.size() != 3) {
        throw std::runtime_error("YOLOv5-Face expected three detection heads");
    }
    const auto &modelCfg = state.config.model();
    const int inputW = state.config.preprocess().imageWidth;
    const int inputH = state.config.preprocess().imageHeight;
    for (size_t branch = 0; branch < outputs.size(); ++branch) {
        const auto &shape = shapeOf(outputs[branch]);
        if (!outputs[branch].data || shape.size() != 5 || shape[0] != 1 ||
            shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0 ||
            shape[4] != kFaceFeatures) {
            throw std::runtime_error("unexpected YOLOv5-Face output layout");
        }
        const int gridH = static_cast<int>(shape[2]);
        const int gridW = static_cast<int>(shape[3]);
        const float strideX = static_cast<float>(inputW) / gridW;
        const float strideY = static_cast<float>(inputH) / gridH;
        const float *data = outputs[branch].data;
        for (int anchor = 0; anchor < 3; ++anchor) {
            for (int gridY = 0; gridY < gridH; ++gridY) {
                for (int gridX = 0; gridX < gridW; ++gridX) {
                    const size_t offset =
                        (((static_cast<size_t>(anchor) * gridH + gridY) *
                          gridW + gridX) * kFaceFeatures);
                    const float score = sigmoid(data[offset + 4]) *
                                        sigmoid(data[offset + 15]);
                    if (score < modelCfg.confThreshold) continue;
                    const float centerX =
                        (sigmoid(data[offset]) * 2.0f - 0.5f + gridX) * strideX;
                    const float centerY =
                        (sigmoid(data[offset + 1]) * 2.0f - 0.5f + gridY) * strideY;
                    const float widthScale = sigmoid(data[offset + 2]) * 2.0f;
                    const float heightScale = sigmoid(data[offset + 3]) * 2.0f;
                    const float width = widthScale * widthScale *
                                        kAnchors[branch][anchor][0];
                    const float height = heightScale * heightScale *
                                         kAnchors[branch][anchor][1];
                    state.addBox(centerX - width * 0.5f,
                                 centerY - height * 0.5f,
                                 centerX + width * 0.5f,
                                 centerY + height * 0.5f,
                                 score, 0);
                }
            }
        }
    }
}

void decodeYoloV5Gesture(const std::vector<TensorView> &outputs,
                         DecoderState &state)
{
    if (outputs.size() != 1 || !outputs[0].data) {
        throw std::runtime_error("YOLOv5-Gesture expected one decoded output");
    }
    const auto &shape = shapeOf(outputs[0]);
    if (shape.size() != 3 || shape[0] != 1 ||
        shape[1] <= 0 || shape[2] != 24) {
        throw std::runtime_error("unexpected YOLOv5-Gesture output layout");
    }
    constexpr int kFeatures = 24;
    constexpr int kClassCount = kFeatures - 5;
    const auto &modelCfg = state.config.model();
    for (int64_t anchor = 0; anchor < shape[1]; ++anchor) {
        const float *row = outputs[0].data + anchor * kFeatures;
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
        const float width = row[2];
        const float height = row[3];
        state.addBox(row[0] - width * 0.5f,
                     row[1] - height * 0.5f,
                     row[0] + width * 0.5f,
                     row[1] + height * 0.5f,
                     bestScore, bestClass);
    }
}

void decodeDfl(const std::vector<TensorView> &outputs,
               bool segmentation, DecoderState &state)
{
    constexpr int kTensorsPerBranch = 3;
    constexpr int kDflBins = 16;
    constexpr int kMaskChannels = 32;
    const size_t expectedOutputs = segmentation ? 13 : 9;
    if (outputs.size() != expectedOutputs) {
        throw std::runtime_error("unexpected DFL output count");
    }
    const auto &modelCfg = state.config.model();
    const auto &postCfg = state.config.postprocess();
    const bool filterClasses = state.applyClassFilter &&
                               !postCfg.classFilter.empty();
    const int inputW = state.config.preprocess().imageWidth;
    const int inputH = state.config.preprocess().imageHeight;
    for (size_t branch = 0; branch < 3; ++branch) {
        const size_t base = branch * kTensorsPerBranch;
        const auto &boxShape = shapeOf(outputs[base]);
        const auto &scoreShape = shapeOf(outputs[base + 1]);
        if (!outputs[base].data || !outputs[base + 1].data ||
            !outputs[base + 2].data || boxShape.size() != 4 ||
            scoreShape.size() != 4 || boxShape[1] != 4 * kDflBins ||
            boxShape[2] <= 0 || boxShape[3] <= 0 || scoreShape[1] <= 0) {
            throw std::runtime_error("unexpected multi-output DFL tensor shape");
        }
        const int gridH = static_cast<int>(boxShape[2]);
        const int gridW = static_cast<int>(boxShape[3]);
        const int anchors = gridH * gridW;
        const int numClasses = static_cast<int>(scoreShape[1]);
        const float strideX = static_cast<float>(inputW) / gridW;
        const float strideY = static_cast<float>(inputH) / gridH;
        const float *boxData = outputs[base].data;
        const float *scoreData = outputs[base + 1].data;
        const float *scoreSum = outputs[base + 2].data;

        for (int anchor = 0; anchor < anchors; ++anchor) {
            if (scoreSum[anchor] < modelCfg.confThreshold) continue;
            float bestScore = -1.0f;
            int bestClass = -1;
            for (int classId = 0; classId < numClasses; ++classId) {
                if (filterClasses &&
                    std::find(postCfg.classFilter.begin(),
                              postCfg.classFilter.end(), classId) ==
                        postCfg.classFilter.end()) continue;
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
            const bool added = state.addBox(
                centerX - distance[0] * strideX,
                centerY - distance[1] * strideY,
                centerX + distance[2] * strideX,
                centerY + distance[3] * strideY,
                bestScore, bestClass);
            if (added && segmentation) {
                if (!outputs[9 + branch].data) {
                    throw std::runtime_error("missing segmentation coefficients");
                }
                state.maskCoefficients.emplace_back();
                auto &coefficients = state.maskCoefficients.back();
                const float *coeffData = outputs[9 + branch].data;
                for (int channel = 0; channel < kMaskChannels; ++channel) {
                    coefficients[static_cast<size_t>(channel)] =
                        coeffData[channel * anchors + anchor];
                }
            }
        }
    }
}

void decodePose(const std::vector<TensorView> &outputs, DecoderState &state)
{
    if (outputs.size() != 1 || !outputs[0].data) {
        throw std::runtime_error("unexpected YOLOv8-Pose output count");
    }
    const auto &shape = shapeOf(outputs[0]);
    if (shape.size() != 3) {
        throw std::runtime_error("unexpected YOLOv8-Pose output layout");
    }
    const int64_t dimA = shape[1];
    const int64_t dimB = shape[2];
    const bool channelsFirst = dimA < dimB;
    const int64_t features = channelsFirst ? dimA : dimB;
    const int64_t anchors = channelsFirst ? dimB : dimA;
    constexpr int kPoseFeatures = 56;
    constexpr int kKeypointCount = 17;
    if (features != kPoseFeatures) {
        throw std::runtime_error("YOLOv8-Pose expected 56 features");
    }
    const float *data = outputs[0].data;
    auto valueAt = [&](int64_t anchor, int64_t feature) {
        return channelsFirst
                   ? data[feature * anchors + anchor]
                   : data[anchor * features + feature];
    };
    const auto &modelCfg = state.config.model();
    const auto &postCfg = state.config.postprocess();
    for (int64_t anchor = 0; anchor < anchors; ++anchor) {
        const float score = valueAt(anchor, 4);
        if (score < modelCfg.confThreshold) continue;

        std::vector<Pipeline::Keypoint> keypoints;
        keypoints.reserve(kKeypointCount);
        int visibleCount = 0;
        for (int keypointIndex = 0;
             keypointIndex < kKeypointCount; ++keypointIndex) {
            const int feature = 5 + keypointIndex * 3;
            const cv::Point2f point = state.mapPoint(
                valueAt(anchor, feature), valueAt(anchor, feature + 1));
            const float keypointScore = valueAt(anchor, feature + 2);
            keypoints.push_back(
                Pipeline::Keypoint{point.x, point.y, keypointScore});
            if (keypointScore >= postCfg.keypointThreshold) ++visibleCount;
        }
        if (visibleCount < 3) continue;

        const float width = valueAt(anchor, 2);
        const float height = valueAt(anchor, 3);
        if (state.addBox(valueAt(anchor, 0) - width * 0.5f,
                         valueAt(anchor, 1) - height * 0.5f,
                         valueAt(anchor, 0) + width * 0.5f,
                         valueAt(anchor, 1) + height * 0.5f,
                         score, 0)) {
            state.keypoints.push_back(std::move(keypoints));
        }
    }
}

void decodeEndToEnd(const std::vector<TensorView> &outputs,
                    DecoderState &state)
{
    if (outputs.size() != 1 || !outputs[0].data) {
        throw std::runtime_error("end-to-end model expected one output");
    }
    const auto &shape = shapeOf(outputs[0]);
    if (shape.size() < 2 || shape.back() != 6) {
        throw std::runtime_error("unexpected end-to-end output layout");
    }
    const int64_t anchors = shape[shape.size() - 2];
    const auto &modelCfg = state.config.model();
    for (int64_t anchor = 0; anchor < anchors; ++anchor) {
        const float *row = outputs[0].data + anchor * 6;
        if (row[4] < modelCfg.confThreshold) continue;
        const int classId = std::max(0, static_cast<int>(std::round(row[5])));
        state.addBox(row[0], row[1], row[2], row[3], row[4], classId);
    }
}

void decodeSingleOutput(const std::vector<TensorView> &outputs,
                        DecoderState &state)
{
    if (outputs.size() != 1 || !outputs[0].data) {
        throw std::runtime_error("decoded model expected one output");
    }
    const auto &shape = shapeOf(outputs[0]);
    if (shape.size() != 2 && shape.size() != 3) {
        throw std::runtime_error("unsupported YOLO output layout");
    }
    const int offset = shape.size() == 3 ? 1 : 0;
    const int64_t dimA = shape[static_cast<size_t>(offset)];
    const int64_t dimB = shape[static_cast<size_t>(offset + 1)];
    if (dimA <= 4 || dimB <= 4 || dimA == dimB) {
        throw std::runtime_error("ambiguous decoded YOLO output shape");
    }
    const bool channelsFirst = dimA < dimB;
    const int64_t features = channelsFirst ? dimA : dimB;
    const int64_t anchors = channelsFirst ? dimB : dimA;
    const int numClasses = static_cast<int>(features - 4);
    const float *data = outputs[0].data;
    auto valueAt = [&](int64_t anchor, int64_t feature) {
        return channelsFirst
                   ? data[feature * anchors + anchor]
                   : data[anchor * features + feature];
    };
    const auto &modelCfg = state.config.model();
    const auto &postCfg = state.config.postprocess();
    const bool filterClasses = state.applyClassFilter &&
                               !postCfg.classFilter.empty();
    for (int64_t anchor = 0; anchor < anchors; ++anchor) {
        float bestScore = -1.0f;
        int bestClass = -1;
        for (int classId = 0; classId < numClasses; ++classId) {
            if (filterClasses &&
                std::find(postCfg.classFilter.begin(),
                          postCfg.classFilter.end(), classId) ==
                    postCfg.classFilter.end()) continue;
            const float score = valueAt(anchor, 4 + classId);
            if (score > bestScore) {
                bestScore = score;
                bestClass = classId;
            }
        }
        if (bestClass < 0 || bestScore < modelCfg.confThreshold) continue;
        const float width = valueAt(anchor, 2);
        const float height = valueAt(anchor, 3);
        state.addBox(valueAt(anchor, 0) - width * 0.5f,
                     valueAt(anchor, 1) - height * 0.5f,
                     valueAt(anchor, 0) + width * 0.5f,
                     valueAt(anchor, 1) + height * 0.5f,
                     bestScore, bestClass);
    }
}

std::vector<std::vector<cv::Point2f>> buildMaskContours(
    int candidateIndex, const TensorView &prototype,
    const DecoderState &state)
{
    std::vector<std::vector<cv::Point2f>> resultContours;
    if (candidateIndex < 0 ||
        candidateIndex >= static_cast<int>(state.maskCoefficients.size()) ||
        !prototype.data) {
        return resultContours;
    }
    const auto &shape = shapeOf(prototype);
    if (shape.size() != 4 || shape[1] != 32 ||
        shape[2] <= 0 || shape[3] <= 0) {
        throw std::runtime_error("unexpected YOLOv8-Seg prototype shape");
    }

    const int protoChannels = static_cast<int>(shape[1]);
    const int protoH = static_cast<int>(shape[2]);
    const int protoW = static_cast<int>(shape[3]);
    const int protoPlane = protoH * protoW;
    const auto &coefficients =
        state.maskCoefficients[static_cast<size_t>(candidateIndex)];
    const auto &box = state.boxes[static_cast<size_t>(candidateIndex)];
    const auto &preCfg = state.config.preprocess();

    auto originalToModel = [&](float x, float y) {
        if (preCfg.letterbox && state.frame.letterboxScale > 0.0f) {
            return cv::Point2f(
                x / state.frame.letterboxScale + state.frame.letterboxPadX,
                y / state.frame.letterboxScale + state.frame.letterboxPadY);
        }
        return cv::Point2f(
            x * preCfg.imageWidth / static_cast<float>(state.frame.imageWidth),
            y * preCfg.imageHeight / static_cast<float>(state.frame.imageHeight));
    };

    const cv::Point2f modelTopLeft =
        originalToModel(static_cast<float>(box.x), static_cast<float>(box.y));
    const cv::Point2f modelBottomRight = originalToModel(
        static_cast<float>(box.x + box.width),
        static_cast<float>(box.y + box.height));
    int protoX1 = static_cast<int>(std::floor(
        modelTopLeft.x * protoW / preCfg.imageWidth));
    int protoY1 = static_cast<int>(std::floor(
        modelTopLeft.y * protoH / preCfg.imageHeight));
    int protoX2 = static_cast<int>(std::ceil(
        modelBottomRight.x * protoW / preCfg.imageWidth));
    int protoY2 = static_cast<int>(std::ceil(
        modelBottomRight.y * protoH / preCfg.imageHeight));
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
                         prototype.data[channel * protoPlane + pixel];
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
                (point.x + protoX1 + 0.5f) * preCfg.imageWidth / protoW;
            const float modelY =
                (point.y + protoY1 + 0.5f) * preCfg.imageHeight / protoH;
            mapped.push_back(state.mapPoint(modelX, modelY));
        }
        resultContours.push_back(std::move(mapped));
    }
    return resultContours;
}

} // namespace

std::vector<Pipeline::DetectionResult> runPostprocess(
    const std::vector<TensorView> &outputs,
    const Config &config,
    PostprocessKind kind,
    bool applyClassFilter,
    const PostprocessFrameInfo &frame)
{
    if (outputs.empty() || !outputs[0].data) {
        throw std::runtime_error("model returned no tensor data");
    }

    DecoderState state(config, applyClassFilter, frame);
    switch (kind) {
    case PostprocessKind::YoloV5Face:
        decodeYoloV5Face(outputs, state);
        break;
    case PostprocessKind::YoloV5Gesture:
        decodeYoloV5Gesture(outputs, state);
        break;
    case PostprocessKind::Dfl:
        decodeDfl(outputs, false, state);
        break;
    case PostprocessKind::SegDfl:
        decodeDfl(outputs, true, state);
        break;
    case PostprocessKind::Pose:
        decodePose(outputs, state);
        break;
    case PostprocessKind::EndToEnd:
        decodeEndToEnd(outputs, state);
        break;
    case PostprocessKind::Decoded:
        decodeSingleOutput(outputs, state);
        break;
    }

    std::vector<int> kept;
    if (kind == PostprocessKind::EndToEnd) {
        kept.resize(state.boxes.size());
        for (int i = 0; i < static_cast<int>(kept.size()); ++i) kept[i] = i;
        std::sort(kept.begin(), kept.end(), [&state](int lhs, int rhs) {
            return state.scores[static_cast<size_t>(lhs)] >
                   state.scores[static_cast<size_t>(rhs)];
        });
    } else {
        kept = classAwareNms(state.boxes, state.scores, state.classIds,
                             config.model().confThreshold,
                             config.model().iouThreshold);
    }

    std::vector<Pipeline::DetectionResult> detections;
    detections.reserve(std::min(
        kept.size(), static_cast<size_t>(config.postprocess().maxDetections)));
    for (int index : kept) {
        const auto &box = state.boxes[static_cast<size_t>(index)];
        Pipeline::DetectionResult detection;
        detection.x1 = static_cast<float>(box.x);
        detection.y1 = static_cast<float>(box.y);
        detection.x2 = static_cast<float>(box.x + box.width);
        detection.y2 = static_cast<float>(box.y + box.height);
        detection.score = state.scores[static_cast<size_t>(index)];
        detection.classId = state.classIds[static_cast<size_t>(index)];
        if (kind == PostprocessKind::Pose &&
            index < static_cast<int>(state.keypoints.size())) {
            detection.keypoints = std::move(
                state.keypoints[static_cast<size_t>(index)]);
        }
        if (kind == PostprocessKind::SegDfl) {
            detection.maskContours = buildMaskContours(index, outputs[12], state);
        }
        detections.push_back(std::move(detection));
        if (static_cast<int>(detections.size()) >=
            config.postprocess().maxDetections) {
            break;
        }
    }
    return detections;
}
