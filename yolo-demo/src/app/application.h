#pragma once

#include <QObject>
#include <memory>
#include "config.h"

class MainWindow;
class PipelineManager;
class ModelManager;

/**
 * @brief 应用生命周期管理
 *
 * 协调各组件的初始化、启动和关闭
 */
class Application : public QObject {
    Q_OBJECT

public:
    Application(QObject *parent = nullptr);
    ~Application();

    bool init(const QString &configPath);
    void show();

    // CLI overrides
    void setLayout(int layout);
    bool setModel(const QString &modelId);

public slots:
    void onLayoutChanged(int layout);
    void onModelChanged(const QString &modelId);
    void onDisplayModeChanged(const QString &mode);
    void onStart();
    void onStop();

private:
    void connectSignals();

    Config config_;
    std::unique_ptr<MainWindow> mainWindow_;
    std::unique_ptr<PipelineManager> pipelineManager_;
    std::unique_ptr<ModelManager> modelManager_;
};
