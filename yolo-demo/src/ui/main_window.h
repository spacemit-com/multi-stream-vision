#pragma once

#include <QMainWindow>
#include <memory>
#include <vector>
#include "app/config.h"
#include "core/pipeline.h"
#include "core/yuv_frame.h"

class VideoGrid;
class ControlPanel;
class StatsPanel;

/**
 * @brief 主窗口
 */
class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(const Config &config, QWidget *parent = nullptr);
    ~MainWindow();

    void setLayout(int layout);
    void setDisplayMode(const QString &mode);
    void clearDisplayFrames();

signals:
    void layoutChangeRequested(int layout);
    void modelChangeRequested(const QString &modelId);
    void displayModeChangeRequested(const QString &mode);
    void startRequested();
    void stopRequested();

public slots:
    /// 显示通路：更新某路 YUV 底图
    void onDisplayFrameReady(int channelId, const YuvFrame &frame);
    /// 算法通路：更新某路检测框
    void onDetectionsReady(int channelId,
                           const std::vector<Pipeline::DetectionResult> &detections);
    void onStatsUpdated(int channelId, float fps, int detectionCount, float latencyMs);

private:
    void setupUi();

    const Config &config_;
    VideoGrid *videoGrid_ = nullptr;
    ControlPanel *controlPanel_ = nullptr;
    StatsPanel *statsPanel_ = nullptr;
};
