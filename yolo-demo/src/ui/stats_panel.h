#pragma once

#include <QWidget>
#include <QTableWidget>

/**
 * @brief 统计面板
 *
 * 显示各路的FPS、检测数、延迟等统计信息
 */
class StatsPanel : public QWidget {
    Q_OBJECT

public:
    explicit StatsPanel(int channelCount, QWidget *parent = nullptr);
    ~StatsPanel() = default;

    void setChannelCount(int count);
    void updateStats(int channelId, float fps, int detectionCount, float latencyMs);
    void setExpanded(bool expanded);

private:
    void setupUi();

    int channelCount_;
    QTableWidget *table_ = nullptr;
};
