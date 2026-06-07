#pragma once

#include <QWidget>
#include <QImage>
#include <QPainter>
#include <vector>
#include "core/pipeline.h"

/**
 * @brief 单路视频渲染Widget
 *
 * 渲染视频帧并叠加OSD (bbox + label + FPS)
 */
class VideoWidget : public QWidget {
    Q_OBJECT

public:
    explicit VideoWidget(int channelId, QWidget *parent = nullptr);
    ~VideoWidget();

    void updateFrame(const QImage &frame,
                     const std::vector<Pipeline::DetectionResult> &detections);

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    void drawDetections(QPainter &painter, float scaleX, float scaleY);

    int channelId_;
    QImage currentFrame_;
    std::vector<Pipeline::DetectionResult> detections_;

    // Color palette for class labels
    static QColor getClassColor(int classId);
};
