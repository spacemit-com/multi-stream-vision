#include <QApplication>
#include <QCommandLineParser>
#include <QTimer>
#include <string>
#include "app/application.h"
#include "core/pipeline.h"
#include "core/yuv_frame.h"
#include "utils/logger.h"

int main(int argc, char *argv[])
{
    QApplication qtApp(argc, argv);
    QApplication::setApplicationName("yolo-demo");
    QApplication::setApplicationVersion("1.0.0");
    QApplication::setOrganizationName("SpacemiT");

    // 注册跨线程队列连接所需的自定义元类型
    qRegisterMetaType<YuvFrame>("YuvFrame");
    qRegisterMetaType<Pipeline::FrameResult>("Pipeline::FrameResult");
    // Pipeline::frameProcessed 信号在类内声明，省略了 Pipeline:: 前缀，
    // moc 记录的参数类型名是裸名 "FrameResult"。队列连接按该名查找元类型，
    // 故必须用同名再注册一次，否则报 "cannot queue arguments of type 'FrameResult'"。
    qRegisterMetaType<Pipeline::FrameResult>("FrameResult");
    qRegisterMetaType<Pipeline::DetectionResult>("Pipeline::DetectionResult");
    qRegisterMetaType<std::vector<Pipeline::DetectionResult>>(
        "std::vector<Pipeline::DetectionResult>");

    // Command line parsing
    QCommandLineParser parser;
    parser.setApplicationDescription("Multi-channel YOLO inference demo");
    parser.addHelpOption();
    parser.addVersionOption();

    QCommandLineOption configOption(
        QStringList() << "c" << "config",
        "Path to config file",
        "path",
        "/usr/share/yolo-demo/configs/default.yaml");
    parser.addOption(configOption);

    QCommandLineOption layoutOption(
        QStringList() << "l" << "layout",
        "Channel layout: 4, 9, or 16",
        "num");
    parser.addOption(layoutOption);

    QCommandLineOption modelOption(
        QStringList() << "m" << "model",
        "Model ID (e.g., yolov8n, yolov11s)",
        "id");
    parser.addOption(modelOption);

    parser.process(qtApp);

    // Initialize logger
    Logger::init();
    LOG_INFO("yolo-demo starting...");

    // Create and run application
    Application app;
    if (!app.init(parser.value(configOption))) {
        LOG_ERROR("Application init failed");
        return 1;
    }

    // Override config with CLI options
    if (parser.isSet(layoutOption)) {
        app.setLayout(parser.value(layoutOption).toInt());
    }
    if (parser.isSet(modelOption)) {
        app.setModel(parser.value(modelOption));
    }

    app.show();

    // 无界面(SSH/纯统计)场景下可设 YOLO_AUTOSTART=1 启动后自动开跑，免去点击"开始"。
    if (qEnvironmentVariableIsSet("YOLO_AUTOSTART")) {
        app.onStart();
    }
    bool autoSwitchMsOk = false;
    bool autoSwitchLayoutOk = false;
    const int autoSwitchMs = qEnvironmentVariableIntValue("YOLO_AUTOSWITCH_MS", &autoSwitchMsOk);
    const int autoSwitchLayout =
        qEnvironmentVariableIntValue("YOLO_AUTOSWITCH_LAYOUT", &autoSwitchLayoutOk);
    if (autoSwitchMsOk && autoSwitchLayoutOk && autoSwitchMs > 0 && autoSwitchLayout > 0) {
        QTimer::singleShot(autoSwitchMs, &qtApp, [&app, autoSwitchLayout]() {
            LOG_INFO("YOLO_AUTOSWITCH_LAYOUT reached, switching to layout " +
                     std::to_string(autoSwitchLayout));
            app.onLayoutChanged(autoSwitchLayout);
        });
    }
    bool autoQuitOk = false;
    const int autoQuitMs = qEnvironmentVariableIntValue("YOLO_AUTOQUIT_MS", &autoQuitOk);
    if (autoQuitOk && autoQuitMs > 0) {
        QTimer::singleShot(autoQuitMs, &qtApp, [&]() {
            LOG_INFO("YOLO_AUTOQUIT_MS reached, stopping pipelines...");
            app.onStop();
            qtApp.quit();
        });
    }

    return qtApp.exec();
}
