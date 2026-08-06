#include "stats_panel.h"
#include <QVBoxLayout>
#include <QLabel>
#include <QHeaderView>

StatsPanel::StatsPanel(int channelCount, QWidget *parent)
    : QWidget(parent)
    , channelCount_(channelCount)
{
    setupUi();
}

void StatsPanel::setupUi()
{
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 8, 0, 0);

    auto *title = new QLabel("运行统计", this);
    title->setObjectName("panelTitle");
    title->setAlignment(Qt::AlignCenter);
    layout->addWidget(title);

    // Table
    table_ = new QTableWidget(channelCount_, 4, this);
    table_->setHorizontalHeaderLabels({"通道", "FPS", "检测数", "延迟(ms)"});
    table_->horizontalHeader()->setStretchLastSection(true);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    table_->verticalHeader()->setVisible(false);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionMode(QAbstractItemView::NoSelection);

    // Initialize rows
    for (int i = 0; i < channelCount_; i++) {
        table_->setItem(i, 0, new QTableWidgetItem(QString("CH %1").arg(i)));
        table_->setItem(i, 1, new QTableWidgetItem("--"));
        table_->setItem(i, 2, new QTableWidgetItem("--"));
        table_->setItem(i, 3, new QTableWidgetItem("--"));
    }

    layout->addWidget(table_, 1);
}

void StatsPanel::setChannelCount(int count)
{
    channelCount_ = count;
    table_->setRowCount(count);
    for (int i = 0; i < count; i++) {
        if (!table_->item(i, 0)) {
            table_->setItem(i, 0, new QTableWidgetItem(QString("CH %1").arg(i)));
            table_->setItem(i, 1, new QTableWidgetItem("--"));
            table_->setItem(i, 2, new QTableWidgetItem("--"));
            table_->setItem(i, 3, new QTableWidgetItem("--"));
        }
    }
}

void StatsPanel::updateStats(int channelId, float fps, int detectionCount, float latencyMs)
{
    if (channelId < 0 || channelId >= table_->rowCount()) return;

    table_->item(channelId, 1)->setText(QString::number(fps, 'f', 1));
    table_->item(channelId, 2)->setText(QString::number(detectionCount));
    table_->item(channelId, 3)->setText(QString::number(latencyMs, 'f', 1));

    // Color coding: green=good, yellow=ok, red=poor
    QColor fpsColor;
    if (fps >= 20) fpsColor = QColor(0, 200, 83);
    else if (fps >= 10) fpsColor = QColor(255, 200, 0);
    else fpsColor = QColor(255, 60, 60);
    table_->item(channelId, 1)->setForeground(fpsColor);
}

void StatsPanel::setExpanded(bool expanded)
{
    // In expanded mode (stats-only), give more vertical space
    if (expanded) {
        setMinimumHeight(400);
    } else {
        setMinimumHeight(0);
    }
}
