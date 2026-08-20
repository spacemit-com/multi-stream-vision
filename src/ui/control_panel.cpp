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
    modelCombo_->addItem("YOLOv8 Nano", "yolov8n");
    modelCombo_->addItem("YOLOv8 Small", "yolov8s");
    modelCombo_->addItem("YOLOv8 Medium", "yolov8m");
    modelCombo_->addItem("YOLOv11 Nano", "yolov11n");
    modelCombo_->addItem("YOLOv11 Small", "yolov11s");
    modelCombo_->addItem("YOLOv12 Nano", "yolov12n");
    modelCombo_->addItem("YOLO26 Nano", "yolo26n");
    modelCombo_->addItem("YOLOv5 Nano", "yolov5n");
    modelCombo_->addItem("YOLOv5 Small", "yolov5s");
    modelCombo_->addItem("YOLOv5n Face", "yolov5n-face");
    modelCombo_->addItem("YOLOv5 Gesture", "yolov5-gesture");
    modelCombo_->addItem("YOLOv8 Fire", "yolov8-fire");
    modelCombo_->addItem("YOLOv8 Nano Seg", "yolov8n-seg");
    modelCombo_->addItem("YOLOv8 Small Seg", "yolov8s-seg");
    modelCombo_->addItem("YOLOv8 Nano Pose", "yolov8n-pose");
    modelCombo_->addItem("YOLOv8 Small Pose", "yolov8s-pose");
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


    layout->addStretch();
}
