#pragma once

#include <cstddef>
#include <string>
#include <vector>

enum class PostprocessKind {
    Decoded,
    Dfl,
    EndToEnd,
    YoloV5Face,
    YoloV5Gesture,
    Pose,
    SegDfl,
};

struct ModelSpec {
    std::string id;
    std::string displayName;
    std::string modelFile;
    std::vector<std::string> capabilities;
    PostprocessKind postprocess = PostprocessKind::Decoded;
    // Empty means request every model output. Indices are resolved once when
    // the pipeline starts, never in the per-frame inference path.
    std::vector<size_t> requestedOutputs;
    bool applyClassFilter = true;
    bool visibleInUi = true;
};

const std::vector<ModelSpec> &modelCatalog();
const ModelSpec *findModelSpec(const std::string &id);
