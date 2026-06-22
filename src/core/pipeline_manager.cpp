#include "pipeline_manager.h"
#include "utils/frame_converter.h"
#include "utils/logger.h"
#include <onnxruntime_cxx_api.h>
#include "spacemit_ort_env.h"
#include <QTimer>
#include <algorithm>
#include <thread>
#include <unordered_map>
#include <opencv2/dnn.hpp>

namespace {

std::shared_ptr<Ort::Session> createSession(Ort::Env &env, const std::string &modelPath,
                                            int intraThreads)
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    std::unordered_map<std::string, std::string> epOpts;
    epOpts["SPACEMIT_EP_INTRA_THREAD_NUM"] = std::to_string(intraThreads);
    try {
        SessionOptionsSpaceMITEnvInit(opts, epOpts);
    } catch (const Ort::Exception &e) {
        LOG_WARN("SpaceMIT EP unavailable, fallback to CPU: " + std::string(e.what()));
    }
    return std::make_shared<Ort::Session>(env, modelPath.c_str(), opts);
}

} // namespace

PipelineManager::PipelineManager(const Config &config, ModelManager &modelManager, QObject *parent)
    : QObject(parent)
    , config_(config)
    , modelManager_(modelManager)
{
}

PipelineManager::~PipelineManager()
{
    stop();
}

bool PipelineManager::start(int numChannels)
{
    if (running_) {
        stop();
    }

    const auto &sources = config_.streams().sources;
    int count = std::min(numChannels, static_cast<int>(sources.size()));

    LOG_INFO("Starting " + std::to_string(count) + " pipelines");

    const auto *modelInfo = modelManager_.currentModel();
    if (!modelInfo || !modelInfo->downloaded) {
        LOG_ERROR("Model not available: " + config_.model().id);
        return false;
    }

    const int numSessions = std::max(1, config_.inference().numSessions);
    const int intraThreads = std::max(1, config_.inference().intraThreads);
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo-demo");

    // TCM 块数有限(本板 8 块)，numSessions*intraThreads 超出会导致 EP 抛异常崩溃。
    if (numSessions * intraThreads > 8) {
        LOG_WARN("num_sessions(" + std::to_string(numSessions) + ") * intra_threads(" +
                 std::to_string(intraThreads) + ") > 8 TCM blocks; EP 可能因 TCM 耗尽崩溃");
    }

    sessions_.clear();
    sessions_.reserve(numSessions);
    try {
        for (int s = 0; s < numSessions; ++s) {
            sessions_.push_back(createSession(env, modelInfo->modelPath, intraThreads));
            LOG_INFO("ORT Session " + std::to_string(s) + " created: " + modelInfo->modelPath);
        }
    } catch (const std::exception &e) {
        LOG_ERROR("Failed to load model: " + std::string(e.what()));
        sessions_.clear();
        return false;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    inputName_  = sessions_[0]->GetInputNameAllocated(0, alloc).get();
    outputName_ = sessions_[0]->GetOutputNameAllocated(0, alloc).get();

    for (int i = 0; i < count; i++) {
        auto worker = std::make_unique<InferenceWorker>(i, config_, inputName_, outputName_);
        workers_.push_back(std::move(worker));
    }

    // OpenCL 张量池槽位：每路一个独立前处理线程，最坏情况 count 个线程同时在
    // preprocess()→clone 之间各持一槽，故按 count 配槽避免"tensor pool exhausted"丢帧。
    // 输出随即 clone 到堆并释放 CMA 槽，槽位是短暂周转的，不像每路缓存张量那样常驻；
    // 12 路时 12 槽≈56MB，叠加 12 路解码 VB 池(~437MB)仍在 512MB CMA 内(实测余~18MB)。
    const int tensorSlotCount = std::max(numSessions + 4, count);

    openClPreprocessor_ = std::make_unique<Nv12OpenClPreprocessor>();
    if (!openClPreprocessor_->init(config_, tensorSlotCount)) {
        LOG_ERROR("Failed to initialize NV12 dma-buf OpenCL preprocess");
        stop();
        return false;
    }

    // 统计与每通道队列必须在启动 Pipeline 之前就绪：frameProcessed 用直连
    // (Qt::DirectConnection)，解码线程会立刻回调 onFrameProcessed 入队。
    stats_.resize(count);
    for (auto &s : stats_) {
        s.lastStatTime = std::chrono::steady_clock::now();
    }

    channelQueues_.clear();
    channelQueues_.resize(count);
    readyQueues_.clear();
    readyQueues_.resize(count);
    inferRr_ = 0;
    inferRunning_ = true;

    for (int i = 0; i < count; i++) {
        auto pipeline = std::make_unique<Pipeline>(i, config_);

        connect(pipeline.get(), &Pipeline::displayFrameReady,
                this, &PipelineManager::displayFrameReady);

        // 直连：onFrameProcessed 只是把 NV12 帧塞进本通道输入队列(极轻、不阻塞解码线程)，
        // 真正的前处理在每路独立的 preprocessLoop 线程里做 → 解码/显示不被前处理拖慢。
        connect(pipeline.get(), &Pipeline::frameProcessed,
                this, &PipelineManager::onFrameProcessed, Qt::DirectConnection);

        if (!pipeline->start(sources[i])) {
            LOG_ERROR("Failed to start pipeline " + std::to_string(i));
            stop();
            return false;
        }
        pipelines_.push_back(std::move(pipeline));
    }

    // 每通道一个前处理线程
    preprocessThreads_.clear();
    preprocessThreads_.reserve(count);
    for (int i = 0; i < count; i++) {
        preprocessThreads_.emplace_back(&PipelineManager::preprocessLoop, this, i);
    }

    inferThreads_.clear();
    inferThreads_.reserve(numSessions);
    for (int s = 0; s < numSessions; ++s) {
        inferThreads_.emplace_back(&PipelineManager::inferLoop, this, s);
    }

    running_ = true;
    LOG_INFO("All pipelines started with " + std::to_string(numSessions) + " parallel sessions");
    return true;
}

void PipelineManager::stop()
{
    LOG_INFO("Stopping all pipelines...");
    for (auto &p : pipelines_) {
        p->stop();
    }
    pipelines_.clear();

    // 先停 Pipeline(join 各解码线程)，确保不再有解码线程往 channelQueues_ 入队；
    // 再停前处理线程，最后停推理线程。inferRunning_ 在两个等待谓词各自的锁下置位避免漏唤醒。
    {
        std::lock_guard<std::mutex> lk1(queueMutex_);
        std::lock_guard<std::mutex> lk2(inferQueueMutex_);
        inferRunning_ = false;
    }
    queueCv_.notify_all();         // 唤醒每路前处理线程
    inferQueueCv_.notify_all();    // 唤醒推理线程
    for (auto &t : preprocessThreads_) {
        if (t.joinable()) t.join();
    }
    preprocessThreads_.clear();
    for (auto &t : inferThreads_) {
        if (t.joinable()) t.join();
    }
    inferThreads_.clear();
    for (auto &q : channelQueues_) { std::queue<Pipeline::FrameResult> e; std::swap(q, e); }
    for (auto &q : readyQueues_)   { std::queue<Pipeline::FrameResult> e; std::swap(q, e); }

    openClPreprocessor_.reset();
    workers_.clear();
    sessions_.clear();
    stats_.clear();
    running_ = false;
}

// 直连槽：运行在产出该帧的解码线程上。只做极轻的入队(把 NV12 帧塞进本通道输入队列，
// 深度1 替换最新)，绝不在此做前处理 → 解码线程不被阻塞，解码/显示跑满源帧率。
void PipelineManager::onFrameProcessed(const Pipeline::FrameResult &result)
{
    int ch = result.channelId;
    if (ch < 0 || ch >= static_cast<int>(channelQueues_.size())) return;
    std::lock_guard<std::mutex> lk(queueMutex_);
    auto &q = channelQueues_[ch];
    if (!q.empty()) q.pop();          // 深度1：用最新 NV12 帧替换旧帧
    q.push(result);
    queueCv_.notify_all();            // 唤醒前处理线程(各线程醒来检查是否是自己的通道)
}

// 每通道一个前处理线程：取本通道 NV12 → OpenCL 前处理 → clone 到堆(随即释放 CMA 槽)
// → 存入本通道就绪队列(深度1, 替换最新)。与解码线程解耦，故不影响显示帧率。
void PipelineManager::preprocessLoop(int ch)
{
    while (true) {
        Pipeline::FrameResult frame;
        {
            std::unique_lock<std::mutex> lk(queueMutex_);
            queueCv_.wait(lk, [this, ch] {
                return !inferRunning_ || !channelQueues_[ch].empty();
            });
            if (!inferRunning_) break;
            if (channelQueues_[ch].empty()) continue;
            frame = std::move(channelQueues_[ch].front());
            channelQueues_[ch].pop();
        }

        try {
            // 仅走 GPU OpenCL 前处理，无 CPU blobFromImage 回退。
            auto pp = openClPreprocessor_->preprocess(
                frame.nv12DmaFd, frame.nv12Width, frame.nv12Height,
                frame.nv12Stride, config_);
            // GPU 输出从 CMA 槽位拷到堆内存，随即释放 CMA 槽 → 就绪队列每路缓存张量
            // 都在普通 RAM，不占稀缺 CMA(否则 12 路 12×4.7MB 张量会挤爆解码 VB 池)。
            frame.preprocessed = pp.tensor.clone();
            pp.tensorGuard.reset();
            frame.letterboxScale = pp.scale;
            frame.letterboxPadX = pp.padX;
            frame.letterboxPadY = pp.padY;
            frame.preprocessMs = pp.preprocessMs;
        } catch (const std::exception &e) {
            LOG_WARN("Preprocess failed (ch=" + std::to_string(ch) + "): " + e.what());
            continue;
        }
        frame.nv12Guard.reset();          // 前处理已完成, 立即归还 NV12 解码 buffer

        {
            std::lock_guard<std::mutex> lk(inferQueueMutex_);
            auto &q = readyQueues_[ch];
            if (!q.empty()) q.pop();       // 深度1：用最新张量替换旧的
            q.push(std::move(frame));
        }
        inferQueueCv_.notify_one();
    }
}

void PipelineManager::inferLoop(int sessionId)
{
    while (true) {
        Pipeline::FrameResult frame;
        int ch = -1;
        {
            std::unique_lock<std::mutex> lk(inferQueueMutex_);
            auto anyReady = [this] {
                for (auto &q : readyQueues_) if (!q.empty()) return true;
                return false;
            };
            inferQueueCv_.wait(lk, [&] { return !inferRunning_ || anyReady(); });
            if (!inferRunning_) break;
            // 平均轮询：从共享游标 inferRr_ 起扫描，取下一个有就绪帧的通道(4 session 共享该游标)。
            int n = static_cast<int>(readyQueues_.size());
            for (int i = 0; i < n; i++) {
                int c = (inferRr_ + i) % n;
                if (!readyQueues_[c].empty()) {
                    frame = std::move(readyQueues_[c].front());
                    readyQueues_[c].pop();
                    inferRr_ = (c + 1) % n;
                    ch = c;
                    break;
                }
            }
            if (ch < 0) continue;
        }

        if (ch < 0 || ch >= static_cast<int>(workers_.size())) continue;
        if (sessionId < 0 || sessionId >= static_cast<int>(sessions_.size())) continue;

        auto session = sessions_[sessionId];
        workers_[ch]->submitInfer(session, frame, [this, ch](InferenceWorker::InferResult inferResult) {
            QMetaObject::invokeMethod(this, [this, ch, inferResult]() {
                if (ch < static_cast<int>(stats_.size())) {
                    auto &s = stats_[ch];
                    s.frameCount++;
                    s.detectionCount = static_cast<int>(inferResult.detections.size());
                    s.latencyMs = inferResult.totalMs;
                    auto now = std::chrono::steady_clock::now();
                    auto elapsed = std::chrono::duration<float>(now - s.lastStatTime).count();
                    if (elapsed >= config_.performance().statsIntervalMs / 1000.0f) {
                        s.fps = s.frameCount / elapsed;
                        s.frameCount = 0;
                        s.lastStatTime = now;
                        emit statsUpdated(ch, s.fps, s.detectionCount, s.latencyMs);
                    }
                }
                emit detectionsReady(ch, inferResult.detections);
            }, Qt::QueuedConnection);
        });
    }
}
