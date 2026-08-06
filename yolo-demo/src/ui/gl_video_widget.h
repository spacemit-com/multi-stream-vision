#pragma once

#include <QOpenGLWidget>
#include <QOpenGLFunctions>
#include <QOpenGLShaderProgram>
#include <QOpenGLBuffer>
#include <QColor>
#include <memory>
#include <mutex>
#include <vector>
#include "core/pipeline.h"
#include "core/yuv_frame.h"

/**
 * @brief 单路 OpenGL YUV 视频渲染控件
 *
 * 算法与显示分离架构的显示端：
 *   - 底图通路：直接上传解码出的 NV12 (Y + UV 双纹理)，在 GLSL fragment
 *     shader 内做 YUV→RGB 转换上屏，零 CPU 色彩转换、满解码帧率刷新。
 *   - overlay 通路：检测框作为上层 overlay，paintGL 末尾用 QPainter 叠加
 *     绘制，与底图解耦——检测框可独立、低频更新，也可整体开关。
 *
 * 底图 (updateFrame) 与检测框 (setDetections) 是两个独立入口，
 * 各自按自己的节奏刷新。
 */
class GLVideoWidget : public QOpenGLWidget, protected QOpenGLFunctions {
    Q_OBJECT

public:
    explicit GLVideoWidget(int channelId, QWidget *parent = nullptr);
    ~GLVideoWidget() override;

    /// 底图通路：更新待显示的 NV12 帧 (线程安全，可从信号槽调用)
    void updateFrame(const YuvFrame &frame);
    void clearFrame();

    /// overlay 通路：更新检测框 (与底图解耦，可独立调用)
    void setDetections(const std::vector<Pipeline::DetectionResult> &detections);

    /// 是否绘制检测框 overlay
    void setDrawDetections(bool enabled) { drawDetections_ = enabled; }

protected:
    void initializeGL() override;
    void resizeGL(int w, int h) override;
    void paintGL() override;

private:
    void uploadTextures();      // 上传 Y/UV 纹理 (持锁拷贝后释放)
    void drawDetectionsOverlay(QPainter &painter);
    static QColor getClassColor(int classId);

    int channelId_;

    // Shader & geometry
    std::unique_ptr<QOpenGLShaderProgram> program_;
    QOpenGLBuffer vbo_{QOpenGLBuffer::VertexBuffer};
    GLuint texY_ = 0;
    GLuint texUV_ = 0;
    bool glReady_ = false;

    // 当前帧 (mutex 保护，跨线程写入)
    std::mutex frameMutex_;
    YuvFrame pendingFrame_;     // 待上传的帧
    bool hasNewFrame_ = false;
    int frameW_ = 0;            // 已分配纹理对应的帧尺寸
    int frameH_ = 0;

    // 检测框 (UI 线程访问)
    std::vector<Pipeline::DetectionResult> detections_;
    bool drawDetections_ = true;

    // 显示视口 (letterbox)，paintGL 计算，供 overlay 坐标映射
    float dispScale_ = 1.0f;
    int dispOffsetX_ = 0;
    int dispOffsetY_ = 0;
    int dispW_ = 0;
    int dispH_ = 0;
};
