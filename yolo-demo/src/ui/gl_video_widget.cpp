#include "gl_video_widget.h"
#include "utils/logger.h"
#include <QPainter>
#include <QPen>
#include <QFont>
#include <QPolygonF>
#include <algorithm>
#include <array>
#include <utility>

// 全屏四边形顶点: pos.xy (NDC) + tex.uv
// tex.v 翻转，使纹理原点(左上)与屏幕一致
static const float kQuadVertices[] = {
    // pos        // tex
    -1.0f, -1.0f, 0.0f, 1.0f,
     1.0f, -1.0f, 1.0f, 1.0f,
    -1.0f,  1.0f, 0.0f, 0.0f,
     1.0f,  1.0f, 1.0f, 0.0f,
};

static const char *kVertexShader = R"(
attribute vec2 aPos;
attribute vec2 aTex;
varying vec2 vTex;
void main() {
    vTex = aTex;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

// NV12: Y 平面 (LUMINANCE) + UV 平面 (LUMINANCE_ALPHA, U=luminance, V=alpha)
// BT.601 limited range YUV→RGB
static const char *kFragmentShader = R"(
#ifdef GL_ES
precision mediump float;
#endif
varying vec2 vTex;
uniform sampler2D texY;
uniform sampler2D texUV;
void main() {
    float y = texture2D(texY, vTex).r;
    vec4 uvSample = texture2D(texUV, vTex);
    float u = uvSample.r - 0.5;
    float v = uvSample.a - 0.5;
    // BT.601 limited range
    y = 1.1643 * (y - 0.0625);
    float r = y + 1.5958 * v;
    float g = y - 0.3917 * u - 0.8129 * v;
    float b = y + 2.0170 * u;
    gl_FragColor = vec4(r, g, b, 1.0);
}
)";

GLVideoWidget::GLVideoWidget(int channelId, QWidget *parent)
    : QOpenGLWidget(parent)
    , channelId_(channelId)
{
    setMinimumSize(160, 120);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

GLVideoWidget::~GLVideoWidget()
{
    // 释放 GL 资源需在当前上下文中进行
    makeCurrent();
    if (texY_) glDeleteTextures(1, &texY_);
    if (texUV_) glDeleteTextures(1, &texUV_);
    if (vbo_.isCreated()) vbo_.destroy();
    program_.reset();
    doneCurrent();
}

void GLVideoWidget::updateFrame(const YuvFrame &frame)
{
    if (!frame.isValid()) return;
    {
        std::lock_guard<std::mutex> lock(frameMutex_);
        pendingFrame_ = frame;   // shared_ptr 引用计数 +1
        hasNewFrame_ = true;
    }
    update();  // 触发 paintGL (Qt 自动调度到 UI 线程)
}

void GLVideoWidget::clearFrame()
{
    {
        std::lock_guard<std::mutex> lock(frameMutex_);
        pendingFrame_ = YuvFrame{};
        hasNewFrame_ = false;
    }
}

void GLVideoWidget::setDetections(const std::vector<Pipeline::DetectionResult> &detections)
{
    detections_ = detections;
    update();
}

void GLVideoWidget::initializeGL()
{
    initializeOpenGLFunctions();
    glClearColor(0.10f, 0.10f, 0.18f, 1.0f);

    program_ = std::make_unique<QOpenGLShaderProgram>();
    if (!program_->addShaderFromSourceCode(QOpenGLShader::Vertex, kVertexShader)) {
        LOG_ERROR("GLVideoWidget vertex shader compile failed: " +
                  program_->log().toStdString());
    }
    if (!program_->addShaderFromSourceCode(QOpenGLShader::Fragment, kFragmentShader)) {
        LOG_ERROR("GLVideoWidget fragment shader compile failed: " +
                  program_->log().toStdString());
    }
    program_->bindAttributeLocation("aPos", 0);
    program_->bindAttributeLocation("aTex", 1);
    if (!program_->link()) {
        LOG_ERROR("GLVideoWidget shader link failed: " + program_->log().toStdString());
    }

    vbo_.create();
    vbo_.bind();
    vbo_.allocate(kQuadVertices, sizeof(kQuadVertices));
    vbo_.release();

    glGenTextures(1, &texY_);
    glGenTextures(1, &texUV_);
    for (GLuint tex : {texY_, texUV_}) {
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glBindTexture(GL_TEXTURE_2D, 0);

    glReady_ = true;
}

void GLVideoWidget::resizeGL(int, int)
{
    // 视口在 paintGL 内根据帧宽高比 (letterbox) 计算
}

void GLVideoWidget::uploadTextures()
{
    YuvFrame frame;
    {
        std::lock_guard<std::mutex> lock(frameMutex_);
        if (!hasNewFrame_) return;
        frame = std::move(pendingFrame_);
        pendingFrame_ = YuvFrame{};
        hasNewFrame_ = false;
    }
    if (!frame.isValid()) return;

    const int w = frame.width;
    const int h = frame.height;
    const bool realloc = (w != frameW_ || h != frameH_);
    frameW_ = w;
    frameH_ = h;

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    // Y plane: LUMINANCE, w x h
    glBindTexture(GL_TEXTURE_2D, texY_);
    if (realloc) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, w, h, 0,
                     GL_LUMINANCE, GL_UNSIGNED_BYTE, frame.yPlane());
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h,
                        GL_LUMINANCE, GL_UNSIGNED_BYTE, frame.yPlane());
    }

    // UV plane: LUMINANCE_ALPHA (U->luminance/.r, V->alpha/.a), (w/2) x (h/2)
    glBindTexture(GL_TEXTURE_2D, texUV_);
    if (realloc) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE_ALPHA, w / 2, h / 2, 0,
                     GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, frame.uvPlane());
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w / 2, h / 2,
                        GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, frame.uvPlane());
    }
    glBindTexture(GL_TEXTURE_2D, 0);
}

void GLVideoWidget::paintGL()
{
    glClear(GL_COLOR_BUFFER_BIT);

    if (!glReady_ || !program_) return;

    uploadTextures();

    if (frameW_ <= 0 || frameH_ <= 0) {
        return;  // 还没有帧
    }

    // 计算 letterbox 视口 (保持宽高比)
    const int wW = width();
    const int wH = height();
    const float dpr = static_cast<float>(devicePixelRatioF());
    const int fbW = static_cast<int>(wW * dpr);
    const int fbH = static_cast<int>(wH * dpr);

    float frameAR = static_cast<float>(frameW_) / frameH_;
    float widgetAR = static_cast<float>(wW) / wH;

    if (widgetAR > frameAR) {
        dispH_ = wH;
        dispW_ = static_cast<int>(wH * frameAR);
    } else {
        dispW_ = wW;
        dispH_ = static_cast<int>(wW / frameAR);
    }
    dispOffsetX_ = (wW - dispW_) / 2;
    dispOffsetY_ = (wH - dispH_) / 2;
    dispScale_ = static_cast<float>(dispW_) / frameW_;

    // GL 视口使用 framebuffer 像素 (考虑 DPR)，y 轴翻转
    int vpX = static_cast<int>(dispOffsetX_ * dpr);
    int vpY = static_cast<int>(dispOffsetY_ * dpr);
    int vpW = static_cast<int>(dispW_ * dpr);
    int vpH = static_cast<int>(dispH_ * dpr);
    glViewport(vpX, fbH - vpY - vpH, vpW, vpH);

    program_->bind();
    vbo_.bind();
    program_->enableAttributeArray(0);
    program_->setAttributeBuffer(0, GL_FLOAT, 0, 2, 4 * sizeof(float));
    program_->enableAttributeArray(1);
    program_->setAttributeBuffer(1, GL_FLOAT, 2 * sizeof(float), 2, 4 * sizeof(float));

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texY_);
    program_->setUniformValue("texY", 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, texUV_);
    program_->setUniformValue("texUV", 1);

    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    program_->disableAttributeArray(0);
    program_->disableAttributeArray(1);
    vbo_.release();
    program_->release();

    // ===== overlay: 检测框 + 通道标签 (QPainter over GL) =====
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    if (drawDetections_) {
        drawDetectionsOverlay(painter);
    }
    painter.setPen(QColor(255, 255, 255, 200));
    static const QFont kChFont("sans-serif", 10, QFont::Bold);
    painter.setFont(kChFont);
    painter.drawText(dispOffsetX_ + 4, dispOffsetY_ + 16,
                     QString("CH %1").arg(channelId_));
    painter.end();
}

void GLVideoWidget::drawDetectionsOverlay(QPainter &painter)
{
    static constexpr std::array<std::array<int, 2>, 19> kCocoSkeleton = {{
        {{15, 13}}, {{13, 11}}, {{16, 14}}, {{14, 12}}, {{11, 12}},
        {{5, 11}}, {{6, 12}}, {{5, 6}}, {{5, 7}}, {{6, 8}},
        {{7, 9}}, {{8, 10}}, {{1, 2}}, {{0, 1}}, {{0, 2}},
        {{1, 3}}, {{2, 4}}, {{3, 5}}, {{4, 6}}
    }};
    constexpr float kVisibleThreshold = 0.2f;

    for (const auto &det : detections_) {
        const QColor classColor = getClassColor(det.classId);

        QColor maskColor = classColor;
        maskColor.setAlpha(80);
        painter.setPen(Qt::NoPen);
        painter.setBrush(maskColor);
        for (const auto &contour : det.maskContours) {
            QPolygonF polygon;
            polygon.reserve(static_cast<int>(contour.size()));
            for (const auto &point : contour) {
                polygon << QPointF(dispOffsetX_ + point.x * dispScale_,
                                   dispOffsetY_ + point.y * dispScale_);
            }
            if (polygon.size() >= 3) painter.drawPolygon(polygon);
        }

        if (det.keypoints.size() == 17) {
            painter.setBrush(Qt::NoBrush);
            painter.setPen(QPen(QColor(255, 215, 0, 220), 2));
            for (const auto &edge : kCocoSkeleton) {
                const auto &a = det.keypoints[static_cast<size_t>(edge[0])];
                const auto &b = det.keypoints[static_cast<size_t>(edge[1])];
                if (a.score < kVisibleThreshold || b.score < kVisibleThreshold) continue;
                painter.drawLine(
                    QPointF(dispOffsetX_ + a.x * dispScale_,
                            dispOffsetY_ + a.y * dispScale_),
                    QPointF(dispOffsetX_ + b.x * dispScale_,
                            dispOffsetY_ + b.y * dispScale_));
            }
            painter.setPen(Qt::NoPen);
            painter.setBrush(QColor(0, 255, 180, 230));
            const float radius = std::max(2.0f, 3.0f * dispScale_);
            for (const auto &keypoint : det.keypoints) {
                if (keypoint.score < kVisibleThreshold) continue;
                const QPointF center(dispOffsetX_ + keypoint.x * dispScale_,
                                     dispOffsetY_ + keypoint.y * dispScale_);
                painter.drawEllipse(center, radius, radius);
            }
        }

        // 检测框坐标 (原始帧空间) → 显示空间
        float x = dispOffsetX_ + det.x1 * dispScale_;
        float y = dispOffsetY_ + det.y1 * dispScale_;
        float w = (det.x2 - det.x1) * dispScale_;
        float h = (det.y2 - det.y1) * dispScale_;

        painter.setBrush(Qt::NoBrush);
        painter.setPen(QPen(classColor, 2));
        painter.drawRect(QRectF(x, y, w, h));
    }
}

QColor GLVideoWidget::getClassColor(int classId)
{
    static const QColor palette[] = {
        QColor(255, 56, 56),   QColor(255, 157, 151), QColor(255, 112, 31),
        QColor(255, 178, 29),  QColor(207, 210, 49),  QColor(72, 249, 10),
        QColor(146, 204, 23),  QColor(61, 219, 134),  QColor(26, 147, 52),
        QColor(0, 212, 187),   QColor(44, 153, 168),  QColor(0, 194, 255),
        QColor(52, 69, 147),   QColor(100, 115, 255), QColor(0, 24, 236),
        QColor(132, 56, 255),  QColor(82, 0, 133),    QColor(203, 56, 255),
        QColor(255, 149, 200), QColor(255, 55, 199),
    };
    if (classId < 0) classId = 0;
    return palette[classId % 20];
}
