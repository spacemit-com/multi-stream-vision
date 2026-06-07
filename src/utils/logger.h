#pragma once

#include <string>
#include <iostream>
#include <chrono>
#include <ctime>

/**
 * @brief 简单日志工具
 */
class Logger {
public:
    enum Level { DEBUG, INFO, WARN, ERROR };

    static void init(Level level = INFO) { level_ = level; }

    static void log(Level level, const std::string &msg) {
        if (level < level_) return;

        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);
        char buf[32];
        std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&time));

        const char *levelStr[] = {"DBG", "INF", "WRN", "ERR"};
        std::cerr << "[" << buf << "] " << levelStr[level] << " " << msg << "\n";
    }

private:
    static inline Level level_ = INFO;
};

#define LOG_DEBUG(msg) Logger::log(Logger::DEBUG, msg)
#define LOG_INFO(msg)  Logger::log(Logger::INFO, msg)
#define LOG_WARN(msg)  Logger::log(Logger::WARN, msg)
#define LOG_ERROR(msg) Logger::log(Logger::ERROR, msg)
