#include "display_frame_handoff.h"

#include <QMetaObject>

DisplayFrameHandoff::DisplayFrameHandoff(QObject *parent)
    : QObject(parent)
{
}

void DisplayFrameHandoff::reset(int channelCount)
{
    std::lock_guard<std::mutex> lk(mutex_);
    generation_++;
    accepting_ = true;
    frames_.assign(static_cast<size_t>(channelCount), YuvFrame{});
    emitPending_.assign(static_cast<size_t>(channelCount), 0);
}

void DisplayFrameHandoff::stopAndClear()
{
    {
        std::lock_guard<std::mutex> lk(mutex_);
        generation_++;
        accepting_ = false;
        frames_.clear();
        emitPending_.clear();
    }
    emit framesCleared();
}

void DisplayFrameHandoff::onDecodedFrame(int channelId, const YuvFrame &frame)
{
    if (!frame.isValid()) return;

    uint64_t generation = 0;
    bool shouldSchedule = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!accepting_ ||
            channelId < 0 ||
            channelId >= static_cast<int>(frames_.size())) {
            return;
        }
        const size_t idx = static_cast<size_t>(channelId);
        frames_[idx] = frame;
        generation = generation_;
        if (!emitPending_[idx]) {
            emitPending_[idx] = 1;
            shouldSchedule = true;
        }
    }

    if (shouldSchedule) {
        QMetaObject::invokeMethod(
            this,
            [this, channelId, generation]() {
                emitLatest(channelId, generation);
            },
            Qt::QueuedConnection);
    }
}

void DisplayFrameHandoff::emitLatest(int channelId, uint64_t generation)
{
    YuvFrame frame;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!accepting_ ||
            generation != generation_ ||
            channelId < 0 ||
            channelId >= static_cast<int>(frames_.size())) {
            return;
        }
        const size_t idx = static_cast<size_t>(channelId);
        frame = frames_[idx];
        emitPending_[idx] = 0;
    }

    if (frame.isValid()) {
        emit frameReady(channelId, frame);
    }
}
