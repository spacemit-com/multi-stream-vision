#include "main_window.h"
#include "video_grid.h"
#include "control_panel.h"
#include "stats_panel.h"
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QSplitter>
#include <QFile>

MainWindow::MainWindow(const Config &config, QWidget *parent)
    : QMainWindow(parent)
    , config_(config)
{
    setupUi();
}

MainWindow::~MainWindow() = default;

void MainWindow::setupUi()
{
    setWindowTitle("YOLO Demo - Multi-Channel Inference");
    resize(1280, 800);

    // Load stylesheet
    QFile styleFile(":/styles/main.qss");
    if (styleFile.open(QFile::ReadOnly)) {
        setStyleSheet(QString::fromUtf8(styleFile.readAll()));
        styleFile.close();
    }

    // Central layout: left=video, right=control
    auto *centralWidget = new QWidget(this);
    auto *mainLayout = new QHBoxLayout(centralWidget);
    mainLayout->setContentsMargins(4, 4, 4, 4);
    mainLayout->setSpacing(4);

    // Video grid (expandable)
    videoGrid_ = new VideoGrid(config_.streams().layout, this);
    videoGrid_->setDrawDetections(config_.display().drawDetections);

    // Right panel: control + stats
    auto *rightPanel = new QWidget(this);
    auto *rightLayout = new QVBoxLayout(rightPanel);
    rightLayout->setContentsMargins(0, 0, 0, 0);

    controlPanel_ = new ControlPanel(config_, this);
    statsPanel_ = new StatsPanel(config_.streams().layout, this);

    rightLayout->addWidget(controlPanel_);
    rightLayout->addWidget(statsPanel_, 1);
    rightPanel->setFixedWidth(320);

    // Splitter
    auto *splitter = new QSplitter(Qt::Horizontal, this);
    splitter->addWidget(videoGrid_);
    splitter->addWidget(rightPanel);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 0);

    mainLayout->addWidget(splitter);
    setCentralWidget(centralWidget);

    // Connect control panel signals
    connect(controlPanel_, &ControlPanel::layoutChanged,
            this, &MainWindow::layoutChangeRequested);
    connect(controlPanel_, &ControlPanel::modelChanged,
            this, &MainWindow::modelChangeRequested);
    connect(controlPanel_, &ControlPanel::displayModeChanged,
            this, &MainWindow::displayModeChangeRequested);
    connect(controlPanel_, &ControlPanel::startClicked,
            this, &MainWindow::startRequested);
    connect(controlPanel_, &ControlPanel::stopClicked,
            this, &MainWindow::stopRequested);
}

void MainWindow::setLayout(int layout)
{
    videoGrid_->setGridLayout(layout);
    statsPanel_->setChannelCount(layout);
}

void MainWindow::setDisplayMode(const QString &mode)
{
    bool showVideo = (mode == "video");
    videoGrid_->setVisible(showVideo);
    statsPanel_->setExpanded(!showVideo);
}

void MainWindow::clearDisplayFrames()
{
    videoGrid_->clearDisplayFrames();
}

void MainWindow::onDisplayFrameReady(int channelId, const YuvFrame &frame)
{
    videoGrid_->updateDisplayFrame(channelId, frame);
}

void MainWindow::onDetectionsReady(int channelId,
                                   const std::vector<Pipeline::DetectionResult> &detections)
{
    videoGrid_->updateDetections(channelId, detections);
}

void MainWindow::onStatsUpdated(int channelId, float fps,
                                 int detectionCount, float latencyMs)
{
    statsPanel_->updateStats(channelId, fps, detectionCount, latencyMs);
}
