#include "core/model_catalog.h"

#include <set>
#include <stdexcept>

namespace {

void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

} // namespace

int main()
{
    std::set<std::string> ids;
    size_t visibleCount = 0;
    for (const auto &model : modelCatalog()) {
        require(!model.id.empty(), "model id is empty");
        require(!model.displayName.empty(), "display name is empty");
        require(!model.modelFile.empty(), "model path is empty");
        require(ids.insert(model.id).second, "duplicate model id");
        if (model.visibleInUi) ++visibleCount;
    }
    require(visibleCount == 16, "unexpected visible model count");

    const auto *gesture = findModelSpec("yolov5-gesture");
    require(gesture != nullptr, "gesture model missing");
    require(gesture->postprocess == PostprocessKind::YoloV5Gesture,
            "gesture decoder mismatch");
    require(gesture->requestedOutputs.size() == 1,
            "gesture output selection mismatch");
    require(gesture->requestedOutputs[0] == 0,
            "gesture output index mismatch");
    require(!gesture->applyClassFilter,
            "gesture must ignore the COCO class filter");

    const auto *face = findModelSpec("yolov5n-face");
    require(face && face->postprocess == PostprocessKind::YoloV5Face,
            "face decoder mismatch");
    const auto *fire = findModelSpec("yolov8-fire");
    require(fire && fire->postprocess == PostprocessKind::Dfl,
            "fire decoder mismatch");
    require(findModelSpec("missing-model") == nullptr,
            "unknown model unexpectedly resolved");
    return 0;
}
