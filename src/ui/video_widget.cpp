#include "video_widget.h"
#include <QPainter>
#include <QPen>
#include <QFont>

VideoWidget::VideoWidget(int channelId, QWidget *parent)
    : QWidget(parent)
    , channelId_(channelId)
{
    setMinimumSize(160, 120);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    setStyleSheet("background-color: #1a1a2e;");
}

VideoWidget::~VideoWidget() = default;

void VideoWidget::updateFrame(const QImage &frame,
                              const std::vector<Pipeline::DetectionResult> &detections)
{
    currentFrame_ = frame;
    detections_ = detections;
    update();  // Trigger repaint
}

void VideoWidget::paintEvent(QPaintEvent *)
{
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);

    if (currentFrame_.isNull()) {
        // No frame yet - draw placeholder
        painter.fillRect(rect(), QColor(26, 26, 46));
        painter.setPen(QColor(100, 100, 140));
        painter.setFont(QFont("sans-serif", 12));
        painter.drawText(rect(), Qt::AlignCenter,
                         QString("CH %1\nWaiting...").arg(channelId_));
        return;
    }

    // Scale frame to widget size maintaining aspect ratio
    QImage scaled = currentFrame_.scaled(size(), Qt::KeepAspectRatio,
                                         Qt::SmoothTransformation);
    int offsetX = (width() - scaled.width()) / 2;
    int offsetY = (height() - scaled.height()) / 2;
    painter.drawImage(offsetX, offsetY, scaled);

    // Draw OSD: detections
    float scaleX = static_cast<float>(scaled.width()) / currentFrame_.width();
    float scaleY = static_cast<float>(scaled.height()) / currentFrame_.height();

    painter.translate(offsetX, offsetY);
    drawDetections(painter, scaleX, scaleY);

    // Channel label
    painter.setPen(QColor(255, 255, 255, 200));
    painter.setFont(QFont("sans-serif", 10, QFont::Bold));
    painter.drawText(4, 16, QString("CH %1").arg(channelId_));
}

void VideoWidget::drawDetections(QPainter &painter, float scaleX, float scaleY)
{
    QFont labelFont("sans-serif", 9);
    painter.setFont(labelFont);

    for (const auto &det : detections_) {
        QColor color = getClassColor(det.classId);

        // Draw bounding box
        float x = det.x1 * scaleX;
        float y = det.y1 * scaleY;
        float w = (det.x2 - det.x1) * scaleX;
        float h = (det.y2 - det.y1) * scaleY;

        QPen pen(color, 2);
        painter.setPen(pen);
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(QRectF(x, y, w, h));

        // Draw label background
        QString label = QString("%1 %2%")
            .arg(QString::fromStdString(det.label))
            .arg(static_cast<int>(det.score * 100));

        QFontMetrics fm(labelFont);
        int textW = fm.horizontalAdvance(label) + 6;
        int textH = fm.height() + 4;

        painter.setBrush(color);
        painter.setPen(Qt::NoPen);
        painter.drawRect(QRectF(x, y - textH, textW, textH));

        // Draw label text
        painter.setPen(Qt::white);
        painter.drawText(QPointF(x + 3, y - 4), label);
    }
}

QColor VideoWidget::getClassColor(int classId)
{
    // Predefined palette (20 colors, cycle)
    static const QColor palette[] = {
        QColor(255, 56, 56),    // person
        QColor(255, 157, 151),  // bicycle
        QColor(255, 112, 31),   // car
        QColor(255, 178, 29),   // motorcycle
        QColor(207, 210, 49),   // airplane
        QColor(72, 249, 10),    // bus
        QColor(146, 204, 23),   // train
        QColor(61, 219, 134),   // truck
        QColor(26, 147, 52),    // boat
        QColor(0, 212, 187),    // traffic light
        QColor(44, 153, 168),   // fire hydrant
        QColor(0, 194, 255),    // stop sign
        QColor(52, 69, 147),    // parking meter
        QColor(100, 115, 255),  // bench
        QColor(0, 24, 236),     // bird
        QColor(132, 56, 255),   // cat
        QColor(82, 0, 133),     // dog
        QColor(203, 56, 255),   // horse
        QColor(255, 149, 200),  // sheep
        QColor(255, 55, 199),   // cow
    };
    return palette[classId % 20];
}
