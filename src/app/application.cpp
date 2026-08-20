#include "application.h"
#include "core/pipeline_manager.h"
#include "core/model_manager.h"
#include "ui/main_window.h"
#include "utils/logger.h"

Application::Application(QObject *parent)
    : QObject(parent)
{
}

Application::~Application()
{
    if (pipelineManager_) {
        pipelineManager_->stop();
    }
}

bool Application::init(const QString &configPath)
{
    // Load configuration
    if (!config_.load(configPath.toStdString())) {
        // Try local fallback
        if (!config_.load("configs/default.yaml")) {
            LOG_ERROR("No valid config found");
            return false;
        }
    }

    // Initialize model manager
    modelManager_ = std::make_unique<ModelManager>(config_);
    if (!modelManager_->init()) {
        LOG_ERROR("ModelManager init failed");
        return false;
    }

    // Initialize pipeline manager
    pipelineManager_ = std::make_unique<PipelineManager>(config_, *modelManager_);

    // Create main window
    mainWindow_ = std::make_unique<MainWindow>(config_);
    mainWindow_->setDisplayMode(QString::fromStdString(config_.display().mode));

    // Connect signals
    connectSignals();

    LOG_INFO("Application initialized, layout=" +
             std::to_string(config_.streams().layout) +
             " model=" + config_.model().id);
    return true;
}

void Application::show()
{
    if (mainWindow_) {
        mainWindow_->show();
    }
}

void Application::setLayout(int layout)
{
    config_.setLayout(layout);
}

bool Application::setModel(const QString &modelId)
{
    const std::string id = modelId.toStdString();
    if (modelManager_ && !modelManager_->switchModel(id)) {
        return false;
    }
    config_.setModelId(id);
    return true;
}

void Application::connectSignals()
{
    // UI → Application
    connect(mainWindow_.get(), &MainWindow::layoutChangeRequested,
            this, &Application::onLayoutChanged);
    connect(mainWindow_.get(), &MainWindow::modelChangeRequested,
            this, &Application::onModelChanged);
    connect(mainWindow_.get(), &MainWindow::displayModeChangeRequested,
            this, &Application::onDisplayModeChanged);
    connect(mainWindow_.get(), &MainWindow::startRequested,
            this, &Application::onStart);
    connect(mainWindow_.get(), &MainWindow::stopRequested,
            this, &Application::onStop);

    // PipelineManager → UI
    connect(pipelineManager_.get(), &PipelineManager::displayFrameReady,
            mainWindow_.get(), &MainWindow::onDisplayFrameReady);
    connect(pipelineManager_.get(), &PipelineManager::displayFramesCleared,
            mainWindow_.get(), &MainWindow::clearDisplayFrames);
    connect(pipelineManager_.get(), &PipelineManager::detectionsReady,
            mainWindow_.get(), &MainWindow::onDetectionsReady);
    connect(pipelineManager_.get(), &PipelineManager::statsUpdated,
            mainWindow_.get(), &MainWindow::onStatsUpdated);
}

void Application::onLayoutChanged(int layout)
{
    LOG_INFO("Layout changed to: " + std::to_string(layout));
    pipelineManager_->stop();
    config_.setLayout(layout);
    mainWindow_->setLayout(layout);
    pipelineManager_->start(layout);
}

void Application::onModelChanged(const QString &modelId)
{
    LOG_INFO("Model changed to: " + modelId.toStdString());
    pipelineManager_->stop();
    if (!setModel(modelId)) {
        LOG_ERROR("Model switch rejected: " + modelId.toStdString());
        pipelineManager_->start(config_.streams().layout);
        return;
    }
    pipelineManager_->start(config_.streams().layout);
}

void Application::onDisplayModeChanged(const QString &mode)
{
    LOG_INFO("Display mode changed to: " + mode.toStdString());
    config_.setDisplayMode(mode.toStdString());
    pipelineManager_->setDisplayEnabled(mode == "video");
    mainWindow_->setDisplayMode(mode);
}

void Application::onStart()
{
    LOG_INFO("Starting pipelines...");
    pipelineManager_->start(config_.streams().layout);
}

void Application::onStop()
{
    LOG_INFO("Stopping pipelines...");
    pipelineManager_->stop();
}
