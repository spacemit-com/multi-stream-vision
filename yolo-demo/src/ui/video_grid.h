#pragma once

#include <QWidget>
#include <QGridLayout>
#include <vector>
#include <memory>
#include "core/pipeline.h"
#include "core/yuv_frame.h"

class GLVideoWidget;

/**
 * @brief 视频网格显示
 *
 * 动态2x2 / 3x3 / 4x4布局
 */
class VideoGrid : public QWidget {
    Q_OBJECT

public:
    explicit VideoGrid(int layout = 9, QWidget *parent = nullptr);
    ~VideoGrid();

    void setGridLayout(int layout);

    /// 显示通路：更新某路的 YUV 底图 (每帧)
    void updateDisplayFrame(int channelId, const YuvFrame &frame);
    void clearDisplayFrames();
    /// 算法通路：更新某路的检测框 (降频)
    void updateDetections(int channelId,
                          const std::vector<Pipeline::DetectionResult> &detections);
    /// 是否绘制检测框 overlay
    void setDrawDetections(bool enabled);

private:
    void rebuildGrid();

    int layout_ = 9;
    bool drawDetections_ = true;
    QGridLayout *gridLayout_ = nullptr;
    std::vector<GLVideoWidget *> widgets_;
};
