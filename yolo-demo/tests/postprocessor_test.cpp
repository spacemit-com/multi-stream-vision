#include "core/postprocessor.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

PostprocessFrameInfo frameInfo()
{
    PostprocessFrameInfo frame;
    frame.imageWidth = 640;
    frame.imageHeight = 640;
    frame.letterboxScale = 1.0f;
    return frame;
}

void testGesture()
{
    Config config;
    std::vector<float> data(24, 0.0f);
    data[0] = 320.0f;
    data[1] = 240.0f;
    data[2] = 100.0f;
    data[3] = 80.0f;
    data[4] = 0.9f;
    data[5 + 7] = 0.8f;
    std::vector<int64_t> shape = {1, 1, 24};
    const std::vector<TensorView> outputs = {{data.data(), &shape}};

    auto detections = runPostprocess(outputs, config,
                                     PostprocessKind::YoloV5Gesture,
                                     false, frameInfo());
    require(detections.size() == 1, "gesture detection count mismatch");
    require(detections[0].classId == 7, "gesture class mismatch");
    require(std::fabs(detections[0].score - 0.72f) < 1e-5f,
            "gesture score mismatch");
    require(std::fabs(detections[0].x1 - 270.0f) < 1e-5f,
            "gesture box mismatch");
}

void testFace()
{
    Config config;
    std::vector<std::vector<float>> data(3,
        std::vector<float>(3 * 16, -20.0f));
    data[0][0] = 0.0f;
    data[0][1] = 0.0f;
    data[0][2] = 2.0f;
    data[0][3] = 2.0f;
    data[0][4] = 10.0f;
    data[0][15] = 10.0f;
    std::vector<std::vector<int64_t>> shapes(3,
        std::vector<int64_t>{1, 3, 1, 1, 16});
    std::vector<TensorView> outputs;
    for (size_t i = 0; i < data.size(); ++i) {
        outputs.push_back({data[i].data(), &shapes[i]});
    }

    auto detections = runPostprocess(outputs, config,
                                     PostprocessKind::YoloV5Face,
                                     true, frameInfo());
    require(detections.size() == 1, "face detection count mismatch");
    require(detections[0].classId == 0, "face class mismatch");
    require(detections[0].score > 0.99f, "face score mismatch");
}

void testDfl()
{
    Config config;
    std::vector<std::vector<float>> data;
    std::vector<std::vector<int64_t>> shapes;
    for (int branch = 0; branch < 3; ++branch) {
        data.emplace_back(64, -10.0f);
        for (int coord = 0; coord < 4; ++coord) {
            data.back()[coord * 16 + 1] = 10.0f;
        }
        shapes.push_back({1, 64, 1, 1});
        data.emplace_back(1, branch == 0 ? 0.9f : 0.0f);
        shapes.push_back({1, 1, 1, 1});
        data.emplace_back(1, branch == 0 ? 0.9f : 0.0f);
        shapes.push_back({1, 1, 1, 1});
    }
    std::vector<TensorView> outputs;
    for (size_t i = 0; i < data.size(); ++i) {
        outputs.push_back({data[i].data(), &shapes[i]});
    }

    auto detections = runPostprocess(outputs, config, PostprocessKind::Dfl,
                                     true, frameInfo());
    require(detections.size() == 1, "DFL detection count mismatch");
    require(detections[0].score == 0.9f, "DFL score mismatch");
    require(detections[0].x1 == 0.0f, "DFL left edge mismatch");
    require(detections[0].x2 == 640.0f, "DFL right edge mismatch");
}

void testPose()
{
    Config config;
    constexpr int anchors = 57;
    constexpr int features = 56;
    std::vector<float> data(features * anchors, 0.0f);
    auto set = [&](int feature, float value) {
        data[feature * anchors] = value;
    };
    set(0, 320.0f);
    set(1, 320.0f);
    set(2, 100.0f);
    set(3, 120.0f);
    set(4, 0.9f);
    for (int keypoint = 0; keypoint < 17; ++keypoint) {
        set(5 + keypoint * 3, 300.0f + keypoint);
        set(6 + keypoint * 3, 310.0f + keypoint);
        set(7 + keypoint * 3, 0.9f);
    }
    std::vector<int64_t> shape = {1, features, anchors};
    const std::vector<TensorView> outputs = {{data.data(), &shape}};

    auto detections = runPostprocess(outputs, config, PostprocessKind::Pose,
                                     true, frameInfo());
    require(detections.size() == 1, "pose detection count mismatch");
    require(detections[0].keypoints.size() == 17,
            "pose keypoint count mismatch");
}

} // namespace

int main()
{
    testGesture();
    testFace();
    testDfl();
    testPose();
    return 0;
}
