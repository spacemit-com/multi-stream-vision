#include "control_panel.h"
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QGroupBox>

ControlPanel::ControlPanel(const Config &config, QWidget *parent)
    : QWidget(parent)
    , config_(config)
{
    setupUi();
}

void ControlPanel::setupUi()
{
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(8, 8, 8, 8);
    layout->setSpacing(12);

    // Title
    auto *title = new QLabel("控制面板", this);
    title->setObjectName("panelTitle");
    title->setAlignment(Qt::AlignCenter);
    layout->addWidget(title);

    // === Layout Group ===
    auto *layoutGroup = new QGroupBox("路数配置", this);
    auto *layoutGroupLayout = new QHBoxLayout(layoutGroup);
    layoutGroupLayout->addWidget(new QLabel("通道数:"));
    layoutCombo_ = new QComboBox(this);
    layoutCombo_->addItem("4路 (2×2)", 4);
    layoutCombo_->addItem("9路 (3×3)", 9);
    layoutCombo_->addItem("12路 (4×3)", 12);
    layoutCombo_->addItem("16路 (4×4)", 16);
    // Set current
    int idx = layoutCombo_->findData(config_.streams().layout);
    if (idx >= 0) layoutCombo_->setCurrentIndex(idx);
    layoutGroupLayout->addWidget(layoutCombo_);
    layout->addWidget(layoutGroup);

    connect(layoutCombo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int index) {
        emit layoutChanged(layoutCombo_->itemData(index).toInt());
    });

    // === Model Group ===
    auto *modelGroup = new QGroupBox("模型选择", this);
    auto *modelGroupLayout = new QVBoxLayout(modelGroup);
    modelCombo_ = new QComboBox(this);
    modelCombo_->addItem("YOLOv8 Nano (快速)", "yolov8n");
    modelCombo_->addItem("YOLOv8 Small", "yolov8s");
    modelCombo_->addItem("YOLOv8 Medium (精度高)", "yolov8m");
    modelCombo_->addItem("YOLOv11 Nano", "yolov11n");
    modelCombo_->addItem("YOLOv11 Small", "yolov11s");
    modelCombo_->addItem("YOLOv8 Pose (姿态)", "yolov8-pose");
    modelCombo_->addItem("YOLOv8 Seg (分割)", "yolov8-seg");
    modelCombo_->addItem("YOLOv5 Face (人脸)", "yolov5-face");
    // Set current
    idx = modelCombo_->findData(QString::fromStdString(config_.model().id));
    if (idx >= 0) modelCombo_->setCurrentIndex(idx);
    modelGroupLayout->addWidget(modelCombo_);
    layout->addWidget(modelGroup);

    connect(modelCombo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, [this](int index) {
        emit modelChanged(modelCombo_->itemData(index).toString());
    });

    // === Display Mode ===
    auto *displayGroup = new QGroupBox("显示模式", this);
    auto *displayGroupLayout = new QVBoxLayout(displayGroup);
    displayToggle_ = new QCheckBox("启用视频显示", this);
    displayToggle_->setChecked(config_.display().mode == "video");
    displayGroupLayout->addWidget(displayToggle_);
    displayGroupLayout->addWidget(new QLabel(
        "关闭后仅显示统计数据，\n节省GPU/DDR带宽"));
    layout->addWidget(displayGroup);

    connect(displayToggle_, &QCheckBox::toggled, this, [this](bool checked) {
        emit displayModeChanged(checked ? "video" : "stats");
    });

    // === Start/Stop Buttons ===
    auto *btnLayout = new QHBoxLayout();
    startBtn_ = new QPushButton("▶ 开始", this);
    startBtn_->setObjectName("startBtn");
    stopBtn_ = new QPushButton("⏹ 停止", this);
    stopBtn_->setObjectName("stopBtn");
    btnLayout->addWidget(startBtn_);
    btnLayout->addWidget(stopBtn_);
    layout->addLayout(btnLayout);

    connect(startBtn_, &QPushButton::clicked, this, &ControlPanel::startClicked);
    connect(stopBtn_, &QPushButton::clicked, this, &ControlPanel::stopClicked);

    layout->addStretch();
}
