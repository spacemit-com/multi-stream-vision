#include "nv12_opencl_preprocessor.h"

#include "app/config.h"
#include "logger.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>

#undef MIN
#undef MAX
extern "C" {
#include "sys/vb_api.h"
#include "sys/sys_type.h"
}

namespace {

const char *kKernelSource = R"CLC(
__constant sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

__kernel void nv12_image_to_tensor(
    read_only image2d_t y_img,
    read_only image2d_t uv_img,
    __global float* out,
    int in_w,
    int in_h,
    int out_w,
    int out_h,
    float scale,
    int offset_x,
    int offset_y,
    int rgb_order,
    int normalize,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2,
    float pad0,
    float pad1,
    float pad2)
{
    int x = get_global_id(0);
    int y = get_global_id(1);
    if (x >= out_w || y >= out_h) return;

    float src_x = (((float)x + 0.5f - (float)offset_x) * scale) - 0.5f;
    float src_y = (((float)y + 0.5f - (float)offset_y) * scale) - 0.5f;

    float r;
    float g;
    float b;
    if (src_x < -0.5f || src_y < -0.5f ||
        src_x > (float)in_w - 0.5f || src_y > (float)in_h - 0.5f) {
        r = pad0;
        g = pad1;
        b = pad2;
    } else {
        float yv = read_imagef(y_img, smp, (float2)(src_x + 0.5f, src_y + 0.5f)).x * 255.0f;
        float2 uv = read_imagef(uv_img, smp, (float2)(src_x * 0.5f + 0.5f, src_y * 0.5f + 0.5f)).xy * 255.0f;
        float c = yv - 16.0f;
        float d = uv.x - 128.0f;
        float e = uv.y - 128.0f;
        r = clamp(1.16438356f * c + 1.79274107f * e, 0.0f, 255.0f);
        g = clamp(1.16438356f * c - 0.21324861f * d - 0.53290933f * e, 0.0f, 255.0f);
        b = clamp(1.16438356f * c + 2.11240179f * d, 0.0f, 255.0f);
    }

    if (normalize) {
        r *= 1.0f / 255.0f;
        g *= 1.0f / 255.0f;
        b *= 1.0f / 255.0f;
    }

    float c0 = rgb_order ? r : b;
    float c1 = g;
    float c2 = rgb_order ? b : r;
    int plane = out_w * out_h;
    int idx = y * out_w + x;
    out[idx] = (c0 - mean0) * inv_std0;
    out[idx + plane] = (c1 - mean1) * inv_std1;
    out[idx + plane * 2] = (c2 - mean2) * inv_std2;
}
)CLC";

using Clock = std::chrono::steady_clock;

size_t alignUp(size_t v, size_t align) {
    return ((v + align - 1) / align) * align;
}

struct TensorSlot {
    unsigned long buffId = 0;
    int fd = -1;
    void *vir = nullptr;
    bool inUse = false;
    cl_mem clOut = nullptr;   // 输出张量 dmabuf 导入句柄，建池时一次性导入并常驻复用
};

// 按输入 dmabuf fd 缓存导入句柄与 Y/UV image：解码器循环复用同一组 NV12 buffer，
// 每帧重新 clImportMemoryARM 会让 GPU 首次访问该内存触发 MMU 建表/缺页(~65ms)。
// 复用已导入句柄即可让 GPU 映射常驻，kernel 回到 ~1-3ms。
struct CachedInput {
    cl_mem clIn = nullptr;
    cl_mem yImg = nullptr;
    cl_mem uvSub = nullptr;
    cl_mem uvImg = nullptr;
    int w = 0, h = 0, stride = 0;
};

} // namespace

struct Nv12OpenClPreprocessor::Impl {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    // ARM/KHR 扩展函数：ICD 加载器不把它们导出为普通符号，必须运行时按平台取地址。
    clImportMemoryARM_fn importMemory = nullptr;
    clEnqueueAcquireExternalMemObjectsKHR_fn acquireExternal = nullptr;
    clEnqueueReleaseExternalMemObjectsKHR_fn releaseExternal = nullptr;

    unsigned long poolId = 0;
    std::vector<TensorSlot> slots;
    std::unordered_map<int, CachedInput> inputCache_;   // 按输入 dmabuf fd 缓存导入句柄
    int outW = 0;
    int outH = 0;
    int pendingSlots = 0;          // 延迟建池用：记住槽位数，待 VB 就绪后首帧再建
    size_t tensorBytes = 0;

    ~Impl() {
        destroyPool();
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }

    void initOpenCl() {
        if (context) return;

        cl_int err = clGetPlatformIDs(1, &platform, nullptr);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("clGetPlatformIDs failed: " + std::to_string(err));
        }
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("clGetDeviceIDs GPU failed: " + std::to_string(err));
        }
        {
            char dname[256] = {0};
            cl_uint cu = 0, freq = 0;
            clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
            clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
            clGetDeviceInfo(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(freq), &freq, nullptr);
            char binfo[320];
            std::snprintf(binfo, sizeof(binfo),
                "OpenCL preprocess on GPU: '%s' CU=%u maxClock=%uMHz", dname, cu, freq);
            LOG_INFO(binfo);
        }
        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        if (!context || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateContext failed: " + std::to_string(err));
        }

        cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
        queue = clCreateCommandQueueWithProperties(context, device, props, &err);
        if (!queue || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateCommandQueueWithProperties failed: " + std::to_string(err));
        }

        importMemory = reinterpret_cast<clImportMemoryARM_fn>(
            clGetExtensionFunctionAddressForPlatform(platform, "clImportMemoryARM"));
        acquireExternal = reinterpret_cast<clEnqueueAcquireExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueAcquireExternalMemObjectsKHR"));
        releaseExternal = reinterpret_cast<clEnqueueReleaseExternalMemObjectsKHR_fn>(
            clGetExtensionFunctionAddressForPlatform(platform, "clEnqueueReleaseExternalMemObjectsKHR"));
        if (!importMemory) throw std::runtime_error("clImportMemoryARM not available");
        if (!acquireExternal || !releaseExternal) {
            throw std::runtime_error("OpenCL external memory acquire/release not available");
        }

        const char *src = kKernelSource;
        size_t len = std::strlen(kKernelSource);
        program = clCreateProgramWithSource(context, 1, &src, &len, &err);
        if (!program || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateProgramWithSource failed: " + std::to_string(err));
        }
        err = clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t logSize = 0;
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
            std::string log(logSize, '\0');
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), nullptr);
            throw std::runtime_error("clBuildProgram failed: " + std::to_string(err) + "\n" + log);
        }
        kernel = clCreateKernel(program, "nv12_image_to_tensor", &err);
        if (!kernel || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateKernel failed: " + std::to_string(err));
        }
    }

    void releaseInputCache() {
        for (auto &kv : inputCache_) {
            CachedInput &c = kv.second;
            if (c.uvImg) clReleaseMemObject(c.uvImg);
            if (c.uvSub) clReleaseMemObject(c.uvSub);
            if (c.yImg)  clReleaseMemObject(c.yImg);
            if (c.clIn)  clReleaseMemObject(c.clIn);
        }
        inputCache_.clear();
    }

    void destroyPool() {
        releaseInputCache();
        for (auto &slot : slots) {
            if (slot.clOut) clReleaseMemObject(slot.clOut);
            if (slot.buffId) VB_ReleaseBuffer(slot.buffId);
            slot = {};
            slot.fd = -1;
        }
        slots.clear();
        if (poolId) {
            VB_DestroyPool(poolId);
            poolId = 0;
        }
        outW = 0;
        outH = 0;
        tensorBytes = 0;
    }

    bool initPool(int width, int height, int slotCount) {
        if (poolId && outW == width && outH == height &&
            static_cast<int>(slots.size()) == slotCount) {
            return true;
        }

        destroyPool();
        tensorBytes = static_cast<size_t>(width) * height * 3 * sizeof(float);
        VbPoolCfg cfg{};
        cfg.u32BufSize = static_cast<U32>(tensorBytes);
        cfg.u32BufCnt = static_cast<U32>(std::max(1, slotCount));
        cfg.eModId = MPP_ID_SYS;
        cfg.eRemapMode = VBUF_REMAP_MODE_CACHED;
        poolId = VB_CreatePool(&cfg);
        if (!poolId) return false;

        slots.resize(static_cast<size_t>(slotCount));
        for (auto &slot : slots) {
            slot.buffId = VB_GetBuffer(poolId, 1000);
            if (!slot.buffId) {
                destroyPool();
                return false;
            }
            if (VB_GetDmaBufFd(slot.buffId, &slot.fd) != 0 ||
                VB_GetVirAddr(slot.buffId, &slot.vir) != 0) {
                destroyPool();
                return false;
            }
            // 输出 dmabuf 一次性导入并常驻，避免每帧重导触发 GPU 首访缺页
            try {
                slot.clOut = importDmabuf(slot.fd, tensorBytes);
            } catch (const std::exception &e) {
                LOG_ERROR(std::string("import output dmabuf failed: ") + e.what());
                destroyPool();
                return false;
            }
        }
        outW = width;
        outH = height;
        return true;
    }

    int acquireSlot() {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!slots[i].inUse) {
                slots[i].inUse = true;
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    cl_mem importDmabuf(int fd, size_t size) {
        const cl_import_properties_arm props[] = {
            CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM,
            0
        };
        cl_int err = CL_SUCCESS;
        cl_mem mem = importMemory(context, CL_MEM_READ_WRITE, props, &fd, size, &err);
        if (!mem || err != CL_SUCCESS) {
            throw std::runtime_error("clImportMemoryARM failed: " + std::to_string(err));
        }
        return mem;
    }

    cl_mem createYImage(cl_mem nv12, int width, int height, int stride) {
        cl_image_format fmt{};
        fmt.image_channel_order = CL_R;
        fmt.image_channel_data_type = CL_UNORM_INT8;
        cl_image_desc desc{};
        desc.image_type = CL_MEM_OBJECT_IMAGE2D;
        desc.image_width = static_cast<size_t>(width);
        desc.image_height = static_cast<size_t>(height);
        desc.image_row_pitch = static_cast<size_t>(stride);
        desc.buffer = nv12;
        cl_int err = CL_SUCCESS;
        cl_mem img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, nullptr, &err);
        if (!img || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateImage Y failed: " + std::to_string(err));
        }
        return img;
    }

    cl_mem createUvSubBuffer(cl_mem nv12, int height, int stride) {
        cl_buffer_region region{};
        region.origin = static_cast<size_t>(stride) * height;
        region.size = static_cast<size_t>(stride) * height / 2;
        cl_int err = CL_SUCCESS;
        cl_mem sub = clCreateSubBuffer(nv12, CL_MEM_READ_WRITE,
                                       CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
        if (!sub || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateSubBuffer UV failed: " + std::to_string(err));
        }
        return sub;
    }

    cl_mem createUvImage(cl_mem uvSub, int width, int height, int stride) {
        cl_image_format fmt{};
        fmt.image_channel_order = CL_RG;
        fmt.image_channel_data_type = CL_UNORM_INT8;
        cl_image_desc desc{};
        desc.image_type = CL_MEM_OBJECT_IMAGE2D;
        desc.image_width = static_cast<size_t>(width / 2);
        desc.image_height = static_cast<size_t>(height / 2);
        desc.image_row_pitch = static_cast<size_t>(stride);
        desc.buffer = uvSub;
        cl_int err = CL_SUCCESS;
        cl_mem img = clCreateImage(context, CL_MEM_READ_ONLY, &fmt, &desc, nullptr, &err);
        if (!img || err != CL_SUCCESS) {
            throw std::runtime_error("clCreateImage UV failed: " + std::to_string(err));
        }
        return img;
    }
};

Nv12OpenClPreprocessor::Nv12OpenClPreprocessor()
    : impl_(std::make_unique<Impl>())
{
}

Nv12OpenClPreprocessor::~Nv12OpenClPreprocessor() = default;

bool Nv12OpenClPreprocessor::init(const Config &config, int slotCount)
{
    std::lock_guard<std::mutex> lk(mutex_);
    try {
        // 仅初始化 OpenCL 上下文/内核(校验 GPU 可用)；VB 张量池延迟到首帧再建——
        // 因为 VB 子系统由解码器(FileSource::start)初始化，发生在本 init() 之后，
        // 此刻调用 VB_CreatePool 会报 "VB not initialized" 而失败。
        impl_->initOpenCl();
        impl_->pendingSlots = slotCount;
        return true;
    } catch (const std::exception &e) {
        LOG_ERROR("OpenCL preprocess init failed: " + std::string(e.what()));
        return false;
    }
}

Nv12OpenClPreprocessor::Result Nv12OpenClPreprocessor::preprocess(
    int dmaFd, int width, int height, int stride, const Config &config)
{
    std::unique_lock<std::mutex> lk(mutex_);
    Result result;

    if (dmaFd < 0 || width <= 0 || height <= 0) {
        throw std::runtime_error("invalid NV12 dmabuf frame");
    }
    if (stride <= 0) stride = width;
    stride &= ~1;
    width &= ~1;
    height &= ~1;

    const auto &pre = config.preprocess();
    const int outW = pre.imageWidth;
    const int outH = pre.imageHeight;
    // 延迟初始化 VB 张量池：首帧到达时解码器已初始化 VB 子系统。受 mutex_ 串行保护。
    if (outW != impl_->outW || outH != impl_->outH) {
        if (!impl_->initPool(outW, outH, impl_->pendingSlots)) {
            throw std::runtime_error("OpenCL tensor pool init failed (VB_CreatePool)");
        }
    }

    int slotIdx = -1;
    slotCv_.wait(lk, [this, &slotIdx] {
        slotIdx = impl_->acquireSlot();
        return slotIdx >= 0;
    });
    TensorSlot &slot = impl_->slots[slotIdx];

    cl_mem clIn = nullptr;
    cl_mem clOut = nullptr;
    cl_mem yImg = nullptr;
    cl_mem uvImg = nullptr;
    bool acquired = false;

    try {
        const auto t0 = Clock::now();

        // 输出张量：建池时已常驻导入，直接复用
        clOut = slot.clOut;

        // 输入：按 dmabuf fd 缓存导入句柄 + Y/UV image。命中即复用（仅该 fd 首帧导入），
        // 避免每帧重导触发 GPU 首访建表/缺页 (~65ms)。
        CachedInput &ci = impl_->inputCache_[dmaFd];
        const bool cacheMiss =
            (!ci.clIn || ci.w != width || ci.h != height || ci.stride != stride);
        if (cacheMiss) {
            if (ci.uvImg) clReleaseMemObject(ci.uvImg);
            if (ci.uvSub) clReleaseMemObject(ci.uvSub);
            if (ci.yImg)  clReleaseMemObject(ci.yImg);
            if (ci.clIn)  clReleaseMemObject(ci.clIn);
            ci = CachedInput{};
            const size_t nv12Bytes = static_cast<size_t>(stride) * height * 3 / 2;
            cl_mem nIn = nullptr, nY = nullptr, nUvSub = nullptr, nUv = nullptr;
            try {
                nIn    = impl_->importDmabuf(dmaFd, nv12Bytes);
                nY     = impl_->createYImage(nIn, width, height, stride);
                nUvSub = impl_->createUvSubBuffer(nIn, height, stride);
                nUv    = impl_->createUvImage(nUvSub, width, height, stride);
            } catch (...) {
                if (nUv) clReleaseMemObject(nUv);
                if (nUvSub) clReleaseMemObject(nUvSub);
                if (nY) clReleaseMemObject(nY);
                if (nIn) clReleaseMemObject(nIn);
                throw;
            }
            ci.clIn = nIn; ci.yImg = nY; ci.uvSub = nUvSub; ci.uvImg = nUv;
            ci.w = width; ci.h = height; ci.stride = stride;
        }
        clIn = ci.clIn;
        yImg = ci.yImg;
        uvImg = ci.uvImg;

        const float scale = pre.letterbox
            ? std::max(static_cast<float>(width) / outW, static_cast<float>(height) / outH)
            : static_cast<float>(width) / outW;
        const int resizedW = pre.letterbox ? static_cast<int>(width / scale) : outW;
        const int resizedH = pre.letterbox ? static_cast<int>(height / scale) : outH;
        const int padX = pre.letterbox ? (outW - resizedW) / 2 : 0;
        const int padY = pre.letterbox ? (outH - resizedH) / 2 : 0;

        float mean[3] = {0.0f, 0.0f, 0.0f};
        float invStd[3] = {1.0f, 1.0f, 1.0f};
        for (int i = 0; i < 3; ++i) {
            if (i < static_cast<int>(pre.mean.size())) mean[i] = pre.mean[i];
            if (i < static_cast<int>(pre.std.size()) && pre.std[i] != 0.0f) {
                invStd[i] = 1.0f / pre.std[i];
            }
        }
        float pad[3] = {114.0f, 114.0f, 114.0f};
        for (int i = 0; i < 3 && i < static_cast<int>(pre.letterboxColor.size()); ++i) {
            pad[i] = static_cast<float>(pre.letterboxColor[i]);
        }

        const int rgbOrder = pre.pixelFormat != "BGR" ? 1 : 0;
        const int normalize = pre.normalize ? 1 : 0;
        int arg = 0;
        cl_int err = CL_SUCCESS;
        err  = clSetKernelArg(impl_->kernel, arg++, sizeof(cl_mem), &yImg);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(cl_mem), &uvImg);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(cl_mem), &clOut);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &width);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &height);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &outW);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &outH);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &scale);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &padX);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &padY);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &rgbOrder);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(int), &normalize);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &mean[0]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &mean[1]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &mean[2]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &invStd[0]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &invStd[1]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &invStd[2]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &pad[0]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &pad[1]);
        err |= clSetKernelArg(impl_->kernel, arg++, sizeof(float), &pad[2]);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("clSetKernelArg failed: " + std::to_string(err));
        }

        cl_mem acquireMems[2] = {clIn, clOut};
        err = impl_->acquireExternal(impl_->queue, 2, acquireMems, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("acquire external memory failed: " + std::to_string(err));
        }
        acquired = true;

        const size_t global[2] = {
            alignUp(static_cast<size_t>(outW), 16),
            static_cast<size_t>(outH)
        };
        err = clEnqueueNDRangeKernel(impl_->queue, impl_->kernel, 2, nullptr,
                                     global, nullptr, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("clEnqueueNDRangeKernel failed: " + std::to_string(err));
        }

        err = impl_->releaseExternal(impl_->queue, 2, acquireMems, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("release external memory failed: " + std::to_string(err));
        }
        acquired = false;
        clFinish(impl_->queue);                    // 单次同步：acquire→kernel→release 流水

        result.tensorGuard = std::shared_ptr<void>(slot.vir, [this, slotIdx](void *) {
            {
                std::lock_guard<std::mutex> lk(mutex_);
                if (impl_ && slotIdx >= 0 &&
                    slotIdx < static_cast<int>(impl_->slots.size())) {
                    impl_->slots[slotIdx].inUse = false;
                }
            }
            slotCv_.notify_one();
        });
        int sizes[] = {1, 3, outH, outW};
        result.tensor = cv::Mat(4, sizes, CV_32F, slot.vir);
        result.scale = scale;
        result.padX = padX;
        result.padY = padY;
        const auto t1 = Clock::now();
        result.preprocessMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    } catch (...) {
        if (acquired && clIn && clOut) {
            cl_mem acquireMems[2] = {clIn, clOut};
            impl_->releaseExternal(impl_->queue, 2, acquireMems, 0, nullptr, nullptr);
            clFinish(impl_->queue);
        }
        impl_->slots[slotIdx].inUse = false;
        slotCv_.notify_one();
        // clIn/yImg/uvImg 归 inputCache_ 所有、clOut 归 slot 所有，此处不释放
        throw;
    }

    return result;
}
