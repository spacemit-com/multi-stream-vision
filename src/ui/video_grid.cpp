#include "video_grid.h"
#include "gl_video_widget.h"
#include <cmath>

VideoGrid::VideoGrid(int layout, QWidget *parent)
    : QWidget(parent)
    , layout_(layout)
{
    gridLayout_ = new QGridLayout(this);
    gridLayout_->setContentsMargins(0, 0, 0, 0);
    gridLayout_->setSpacing(2);
    setLayout(gridLayout_);
    rebuildGrid();
}

VideoGrid::~VideoGrid() = default;

void VideoGrid::setGridLayout(int layout)
{
    if (layout_ == layout) return;
    layout_ = layout;
    rebuildGrid();
}

void VideoGrid::updateDisplayFrame(int channelId, const YuvFrame &frame)
{
    if (channelId >= 0 && channelId < static_cast<int>(widgets_.size())) {
        widgets_[channelId]->updateFrame(frame);
    }
}

void VideoGrid::clearDisplayFrames()
{
    for (auto *w : widgets_) {
        w->clearFrame();
    }
}

void VideoGrid::updateDetections(int channelId,
                                 const std::vector<Pipeline::DetectionResult> &detections)
{
    if (channelId >= 0 && channelId < static_cast<int>(widgets_.size())) {
        widgets_[channelId]->setDetections(detections);
    }
}

void VideoGrid::setDrawDetections(bool enabled)
{
    drawDetections_ = enabled;
    for (auto *w : widgets_) {
        w->setDrawDetections(enabled);
    }
}

void VideoGrid::rebuildGrid()
{
    clearDisplayFrames();

    // Clear existing
    for (auto *w : widgets_) {
        gridLayout_->removeWidget(w);
        delete w;
    }
    widgets_.clear();

    // Determine grid dimensions
    int cols = static_cast<int>(std::ceil(std::sqrt(layout_)));

    // Create widgets
    for (int i = 0; i < layout_; i++) {
        auto *widget = new GLVideoWidget(i, this);
        widget->setDrawDetections(drawDetections_);
        widgets_.push_back(widget);
        int row = i / cols;
        int col = i % cols;
        gridLayout_->addWidget(widget, row, col);
    }
}
