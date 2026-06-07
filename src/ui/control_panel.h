#pragma once

#include <QWidget>
#include <QComboBox>
#include <QPushButton>
#include <QCheckBox>
#include "app/config.h"

/**
 * @brief 控制面板
 *
 * 提供路数选择、模型切换、显示模式切换等控制
 */
class ControlPanel : public QWidget {
    Q_OBJECT

public:
    explicit ControlPanel(const Config &config, QWidget *parent = nullptr);
    ~ControlPanel() = default;

signals:
    void layoutChanged(int layout);
    void modelChanged(const QString &modelId);
    void displayModeChanged(const QString &mode);
    void startClicked();
    void stopClicked();

private:
    void setupUi();

    const Config &config_;
    QComboBox *layoutCombo_ = nullptr;
    QComboBox *modelCombo_ = nullptr;
    QCheckBox *displayToggle_ = nullptr;
    QPushButton *startBtn_ = nullptr;
    QPushButton *stopBtn_ = nullptr;
};
