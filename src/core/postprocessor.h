#pragma once

#include "app/config.h"
#include "model_catalog.h"
#include "pipeline.h"

#include <cstdint>
#include <vector>

struct TensorView {
    const float *data = nullptr;
    const std::vector<int64_t> *shape = nullptr;
};

struct PostprocessFrameInfo {
    int imageWidth = 0;
    int imageHeight = 0;
    float letterboxScale = 1.0f;
    int letterboxPadX = 0;
    int letterboxPadY = 0;
};

// TensorView borrows ORT-owned or preallocated output memory. This function
// never copies complete tensors or full-resolution masks.
std::vector<Pipeline::DetectionResult> runPostprocess(
    const std::vector<TensorView> &outputs,
    const Config &config,
    PostprocessKind kind,
    bool applyClassFilter,
    const PostprocessFrameInfo &frame);
