#pragma once

#include <QObject>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>
#include "core/yuv_frame.h"

class DisplayFrameHandoff : public QObject {
    Q_OBJECT

public:
    explicit DisplayFrameHandoff(QObject *parent = nullptr);

    void reset(int channelCount);
    void stopAndClear();
    void onDecodedFrame(int channelId, const YuvFrame &frame);

signals:
    void frameReady(int channelId, const YuvFrame &frame);
    void framesCleared();

private:
    void emitLatest(int channelId, uint64_t generation);

    std::mutex mutex_;
    std::vector<YuvFrame> frames_;
    std::vector<char> emitPending_;
    bool accepting_ = false;
    uint64_t generation_ = 0;
};
