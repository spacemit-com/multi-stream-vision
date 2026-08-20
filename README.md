# yolo-demo

面向 SpacemiT K3 RISC-V 平台的多路 YOLO 实时推理演示程序。程序使用 Qt5 提供 4 / 9 / 12 路界面，使用 MPP/VPU 解码本地视频、GPU OpenCL 完成 NV12 前处理，并通过 ONNX Runtime + SpaceMIT Execution Provider 并行推理。

本文档以当前源码 `HEAD` 的实际行为为准。

## 当前能力

- 4、9、12 路网格显示和逐路性能统计。
- 本地 H.264、H.265、MJPEG 视频硬件解码，并在文件结束后循环播放。
- VDEC 直接把本地视频缩放到 640×360，减少解码输出、显示和前处理带宽。
- GPU OpenCL 从 NV12 dma-buf 完成颜色转换、letterbox、归一化和 NCHW 排布。
- OpenCL 输出 tensor 槽直接交给 ORT，避免每次推理复制约 4.7 MiB 的 `1×3×640×640` float tensor。
- 多个 ORT Session 并行运行 SpaceMIT EP；默认 8 Session、每 Session 1 个 EP 线程。
- 每通道 latest-only 队列、跨通道轮询和异步后处理，过载时优先处理新帧。
- 视频显示和算法通路分别限帧；关闭视频显示后不再构造显示帧或上传纹理。
- UI 可切换布局、显示模式、通用检测、人脸、手势、火焰以及 YOLOv8 Pose/Seg 模型；切换时会停止并重新启动流水线。

## 当前限制

- 当前仓库只完整实现了本地文件输入。RTSP/RTMP/HTTP URL 会被识别为网络源，但实际帧需要外部 StreamManager 注入，本仓库没有包含该接入实现。
- 后处理支持通用单输出检测、YOLOv5 Face 原始检测头、YOLOv5 Gesture 解码输出、YOLOv11/YOLOv8 Fire 多分支 DFL、YOLO26 端到端输出、YOLOv8 Pose `[1,56,8400]` 以及 YOLOv8 Seg 13 输出 DFL 格式。
- `nms_type`、tracker、`num_threads`、`providers`、`queue_size` 等字段目前只被解析或保留，尚未参与实际执行，详见“配置说明”。

## 运行架构

```text
本地视频文件
    │
    ├─ Demux
    │
    └─ MPP/VDEC: H.264/H.265/MJPEG → NV12 dma-buf
                                  │
                                  ├─ VDEC 固定缩放到 640×360
                                  │
                                  ▼
                     Pipeline::onFrame(channel)
                       │                  │
                       │                  └─ 算法限帧 infer_stride
                       │                                │
                       ▼                                ▼
              DisplayFrameHandoff            每通道输入队列（深度 1）
              latest-only + display_fps                 │
                       │                                ▼
                       ▼                       2 个 OpenCL 前处理线程
              OpenGL NV12 显示                 NV12 dma-buf import
                                              → RGB/BGR
                                              → letterbox
                                              → normalize
                                              → NCHW float tensor
                                                        │
                                                        ▼
                                              每通道 ready 队列（深度 1）
                                                        │
                                                        ▼
                                          N 个 InferenceDispatcher 线程
                                          N 个独立 ORT Session
                                          SpaceMIT EP 同步 Run
                                                        │
                                                        ▼
                                          每通道独立 postLoop
                                          阈值过滤 → class-aware NMS
                                          → letterbox 坐标还原
                                                        │
                                  ┌─────────────────────┴────────────────────┐
                                  ▼                                          ▼
                           检测框叠加                                  性能统计面板
```

### 过载控制

- 每个通道的前处理输入队列只保留最新一帧。
- 每个通道的前处理完成队列深度固定为 1。
- 两个 OpenCL 前处理器按通道分片，并跳过 ready 队列已满的通道。
- 推理线程用 round-robin 游标跨通道取帧，避免单个通道长期独占。
- OpenCL 输出由预分配 tensor 槽管理；ORT 完成消费后才归还槽。
- ORT 输出形状固定时，每通道预分配 4 个输出槽，后处理完成后归还，不做输出 memcpy。

## 关键实现

```text
yolo-demo/
├── CMakeLists.txt
├── configs/
│   └── default.yaml
├── assets/
│   ├── 1.mp4 ... 7.mp4
│   ├── yolov5/       # yolov5n/s、gesture
│   ├── yolov5_face/  # yolov5n-face
│   ├── yolov8/       # yolov8n/s/m、fire
│   ├── yolov8_pose/  # yolov8n/s-pose
│   ├── yolov8_seg/   # yolov8n/s-seg
│   ├── yolov11/      # yolo11n/s，9 个 DFL 输出
│   ├── yolo12/       # yolo12n
│   └── yolo26/       # yolo26n，端到端 NMS 输出
├── tests/
│   ├── frame_rate_limiter_test.cpp
│   ├── preprocess_scheduler_test.cpp
│   ├── model_catalog_test.cpp
│   └── postprocessor_test.cpp
└── src/
    ├── app/
    │   ├── application.*              # 生命周期和 UI/流水线协调
    │   └── config.*                   # YAML 配置
    ├── core/
    │   ├── file_source.*              # Demux、VDEC、循环播放
    │   ├── pipeline.*                 # 显示/算法分流和限帧
    │   ├── display_frame_handoff.*    # 显示 latest-only 交接
    │   ├── preprocess_stage.*         # 两线程前处理和队列背压
    │   ├── preprocess_scheduler.*     # 前处理通道公平选择
    │   ├── inference_dispatcher.*     # 多 Session 轮询调度
    │   ├── inference_worker.*         # ORT Run、输出槽和后处理队列
    │   ├── model_catalog.*            # 模型路径、输出选择和后处理类型
    │   ├── model_manager.*            # 模型可用性和切换
    │   ├── postprocessor.*            # 零拷贝 tensor view 后处理
    │   └── perf_stats.*               # 分阶段性能统计
    ├── ui/
    │   ├── main_window.*
    │   ├── video_grid.*
    │   ├── gl_video_widget.*
    │   ├── control_panel.*
    │   └── stats_panel.*
    └── utils/
        ├── nv12_opencl_preprocessor.* # dma-buf OpenCL 前处理和 tensor 池
        └── logger.*
```

## 分辨率与数据格式

默认 12 路配置的实际数据链路如下：

| 阶段 | 分辨率 | 格式 | 说明 |
| --- | --- | --- | --- |
| 视频文件 | 1920×1080 或 1920×1200 | H.264、YUV420P | `1.mp4`、`7.mp4` 为 1920×1200@30；其余为 1920×1080 |
| VPU/VDEC 输出 | 640×360 | NV12 8-bit、dma-buf | VDEC 解码时直接硬件缩放 |
| 显示通路 | 640×360 | NV12 | OpenGL 上传 Y、UV 纹理并显示，不经过模型前处理 |
| GPU/OpenCL 输出 | 640×640 | RGB FP32 NCHW | NV12→RGB、letterbox、归一化和 HWC→CHW 在一个 OpenCL kernel 中完成 |
| ONNX 模型输入 | `[1, 3, 640, 640]` | FP32 NCHW | 默认归一化到 `[0, 1]`；shape 和类型必须与模型输入一致 |

`preprocess.image_size` 控制 OpenCL 输出和模型输入尺寸，
`preprocess.pixel_format` 控制 `RGB`/`BGR` 通道顺序。更换模型或修改分辨率时，
需要同步确认 ONNX 输入 shape、VDEC 输出尺寸和 letterbox 配置，不能只修改一个字段。

## 依赖

构建机或目标板需要：

- CMake 3.16+
- C++17 编译器
- Qt5 Core、Gui、Widgets、OpenGL
- OpenCV
- yaml-cpp
- SpacemiT MPP 开发库和头文件
- OpenCL 头文件及运行库
- ONNX Runtime 开发库和头文件
- `spacemit_ort_env.h`
- `libspacemit_ep.so`

常规 Debian 构建依赖示例：

```bash
sudo apt install -y \
  build-essential cmake \
  qtbase5-dev libqt5opengl5-dev \
  libopencv-dev libyaml-cpp-dev \
  opencl-headers ocl-icd-opencl-dev
```

MPP、ONNX Runtime 和 SpaceMIT EP 应使用与目标系统/BSP 匹配的版本。

## 编译

### CMake

```bash
cd /root/release/yolo-demo

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON

cmake --build build -j8
ctest --test-dir build --output-on-failure
```

可执行文件：

```text
/root/release/yolo-demo/build/yolo-demo
```

### Debian 包

```bash
cd /root/release/yolo-demo
sudo apt build-dep .
dpkg-buildpackage -us -uc -b
sudo dpkg -i ../yolo-demo_*.deb
```

安装规则会把：

- 程序安装到 `/usr/bin/yolo-demo`
- 配置安装到 `/usr/share/yolo-demo/configs`
- 模型和视频安装到 `/usr/share/yolo-demo`

## 模型与视频目录

默认配置使用：

```text
/usr/share/yolo-demo/yolov8/yolov8n.q.onnx
/usr/share/yolo-demo/yolov11/yolo11n.q.onnx
/usr/share/yolo-demo/yolov11/yolo11s.q.onnx
/usr/share/yolo-demo/yolo12/yolo12n.q.onnx
/usr/share/yolo-demo/yolo26/yolo26n.q.onnx
/usr/share/yolo-demo/yolov5/yolov5n.q.onnx
/usr/share/yolo-demo/yolov5/yolov5s.q.onnx
/usr/share/yolo-demo/yolov5/yolov5_gesture.q.onnx
/usr/share/yolo-demo/yolov5_face/yolov5n-face_cut.q.onnx
/usr/share/yolo-demo/yolov8/yolov8_fire.q.onnx
/usr/share/yolo-demo/yolov8_pose/yolov8n-pose.q.onnx
/usr/share/yolo-demo/yolov8_pose/yolov8s-pose.q.onnx
/usr/share/yolo-demo/yolov8_seg/yolov8n-seg.q.onnx
/usr/share/yolo-demo/yolov8_seg/yolov8s-seg.q.onnx
/usr/share/yolo-demo/1.mp4
...
/usr/share/yolo-demo/7.mp4
```

这是因为：

```yaml
model:
  cache_dir: /usr/share/yolo-demo

streams:
  sources:
    - /usr/share/yolo-demo/1.mp4
```

从源码目录直接运行时，也必须确保这些安装路径存在，或者复制并修改一份 YAML 指向实际文件。

新增模型来自 `https://archive.spacemit.com/spacemit-ai/model_zoo/vision/`，
文件校验值记录在 `assets/MODELS.sha256`。

模型二进制不纳入 Git。源码目录下载和系统目录部署分别使用：

```bash
./scripts/download_models.sh
sudo ./scripts/download_models.sh /usr/share/yolo-demo
```

| 模型 ID | 模型文件 | 输出布局 |
| --- | --- | --- |
| `yolov11n` | `yolov11/yolo11n.q.onnx` | 3 组 box / class / score-sum DFL 分支，共 9 个输出 |
| `yolov11s` | `yolov11/yolo11s.q.onnx` | 3 组 box / class / score-sum DFL 分支，共 9 个输出 |
| `yolov12n` | `yolo12/yolo12n.q.onnx` | `[1, 84, 8400]` |
| `yolo26n` | `yolo26/yolo26n.q.onnx` | `[1, 300, 6]`，模型内已执行 NMS |
| `yolov5n` | `yolov5/yolov5n.q.onnx` | `[1, 84, 8400]` |
| `yolov5s` | `yolov5/yolov5s.q.onnx` | `[1, 84, 8400]` |
| `yolov5n-face` | `yolov5_face/yolov5n-face_cut.q.onnx` | 3 个 `[1,3,H,W,16]` 原始检测头 |
| `yolov5-gesture` | `yolov5/yolov5_gesture.q.onnx` | `[1,25200,24]`，objectness 与 19 类分数 |
| `yolov8-fire` | `yolov8/yolov8_fire.q.onnx` | 3 组 box / class / score-sum DFL 分支，共 9 个输出 |
| `yolov8n-pose` | `yolov8_pose/yolov8n-pose.q.onnx` | `[1, 56, 8400]`，17×3关键点 |
| `yolov8s-pose` | `yolov8_pose/yolov8s-pose.q.onnx` | `[1, 56, 8400]`，17×3关键点 |
| `yolov8n-seg` | `yolov8_seg/yolov8n-seg.q.onnx` | 13输出：DFL检测头、mask coefficient、prototype |
| `yolov8s-seg` | `yolov8_seg/yolov8s-seg.q.onnx` | 13输出：DFL检测头、mask coefficient、prototype |

## 运行

### 本机桌面运行

```bash
cd /root/release/yolo-demo
./build/yolo-demo -c configs/default.yaml
```

程序显示窗口后会自动调用 `onStart()`，无需额外设置自动启动环境变量。

### 通过 SSH 连接已有 Wayland 会话

变量必须匹配当前桌面用户和 compositor。当前板上常用示例：

```bash
cd /root/release/yolo-demo

QT_QPA_PLATFORM=wayland \
QT_WAYLAND_SHELL_INTEGRATION=xdg-shell \
WAYLAND_DISPLAY=wayland-0 \
XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
./build/yolo-demo -c configs/default.yaml
```

如果桌面用户 UID 不是 1000，需要替换 `XDG_RUNTIME_DIR` 和 DBus 地址。

### 命令行参数

```text
-c, --config <path>   配置文件
-l, --layout <num>    布局路数；当前有效值为 4、9、12
-m, --model <id>      模型 ID
-h, --help
-v, --version
```

示例：

```bash
./build/yolo-demo -c configs/default.yaml -l 12 -m yolov11n
```

可用模型 ID：`yolov5n`、`yolov5s`、`yolov8n`、`yolov8s`、
`yolov8m`、`yolov11n`、`yolov11s`、`yolov12n`、`yolo26n`、
`yolov5n-face`、`yolov5-gesture`、`yolov8-fire`、`yolov8n-pose`、
`yolov8s-pose`、`yolov8n-seg`、`yolov8s-seg`。

### 自动化环境变量

程序始终自动启动流水线。以下变量用于自动测试：

| 环境变量 | 作用 |
| --- | --- |
| `YOLO_AUTOSWITCH_MS` | 启动多少毫秒后切换布局 |
| `YOLO_AUTOSWITCH_LAYOUT` | 与上项配套，目标布局 |
| `YOLO_AUTOQUIT_MS` | 启动多少毫秒后停止流水线并退出 |
| `YOLO_LOG_RESULT_DETAILS` | 输出检测数、关键点数和实例轮廓数，用于功能验证 |

示例：

```bash
YOLO_AUTOSWITCH_MS=10000 \
YOLO_AUTOSWITCH_LAYOUT=9 \
YOLO_AUTOQUIT_MS=30000 \
./build/yolo-demo -c configs/default.yaml
```

## 配置说明

### 生效字段

| 字段 | 说明 |
| --- | --- |
| `streams.layout` | 启动通道数，受 source 数量限制 |
| `streams.sources` | 本地文件路径；URL 输入需要外部接入 |
| `model.id` | 启动模型 ID |
| `model.cache_dir` | 模型根目录 |
| `model.conf_threshold` | 置信度阈值 |
| `model.iou_threshold` | NMS IoU 阈值 |
| `inference.num_sessions` | 并行 ORT Session/推理线程数量 |
| `inference.intra_threads` | `SPACEMIT_EP_INTRA_THREAD_NUM` |
| `inference.infer_fps` | 算法送帧目标；0 表示每个解码帧都送算法 |
| `preprocess.image_size` | OpenCL 输出和模型输入尺寸 |
| `preprocess.pixel_format` | `RGB` 或 `BGR` |
| `preprocess.normalize` | 是否执行归一化 |
| `preprocess.mean/std` | 三通道归一化参数 |
| `preprocess.letterbox` | 是否保持宽高比 |
| `preprocess.letterbox_color` | padding 颜色 |
| `postprocess.max_detections` | 单帧最多保留框数 |
| `postprocess.min_box_size` | 最小检测框尺寸 |
| `postprocess.keypoint_threshold` | Pose关键点可见度阈值 |
| `postprocess.class_filter` | 只计算指定类别；空数组表示全部类别 |
| `display.mode` | `video` 或 `stats` |
| `display.draw_detections` | 是否绘制检测框 |
| `performance.decode_fps` | 本地文件解码节奏 |
| `performance.display_fps` | 显示通路刷新上限 |
| `performance.stats_interval_ms` | PIPE/PERF 日志统计周期 |

`infer_fps` 使用整数 stride：

```text
infer_stride = decode_fps / infer_fps
```

例如 `decode_fps=25`、`infer_fps=10` 时，实际 stride 为 2，算法输入约为 12.5 FPS，而不是精确的 10 FPS。

### 当前保留但未生效的字段

以下字段会被解析或仍出现在 YAML 中，但当前执行路径没有使用：

- `inference.num_threads`
- `inference.providers`：当前始终尝试初始化 SpaceMIT EP
- `inference.queue_size`：实际输入/ready 队列采用固定 latest-only 深度
- `inference.skip_frames`：当前 `Config` 没有读取该字段
- `postprocess.nms_type`：当前始终使用 OpenCV class-aware `NMSBoxes`
- `postprocess.tracker.*`
- `model.config_dir`
- `display.fps_overlay`
- `display.bbox_thickness`
- `display.label_font_size`
- `display.color_palette`

## TCM 与并行配置

SpaceMIT EP 会为推理线程申请 TCM。当前代码要求：

```text
num_sessions × intra_threads <= 8
```

默认推荐：

```yaml
inference:
  num_sessions: 8
  intra_threads: 1
```

启动前查看 TCM 状态：

```bash
spacemit-tcm-smi
```

如果出现：

```text
tcm buffer acquire failed for core id ...
```

先确认没有其他推理进程占用 TCM。只有在确认没有活动推理进程时，才可以执行：

```bash
spacemit-tcm-smi -c
```

不要在 `yolo-demo` 或其他推理程序运行时清理 TCM。

## 性能日志

### PIPE

```text
PIPE ch=0 decoded_fps=... alg_in_fps=... infer_stride=... frame_id=...
```

- `decoded_fps`：VDEC 输出帧率。
- `alg_in_fps`：送入算法通路的帧率。
- `infer_stride`：算法抽帧步长。

### PERF

```text
PERF ch=0 fps=... decode_q=... pre_wait=... pre=...
infer_q=... sess_idle=... run_active=... infer=...
out_copy=... post=... total=... det=...
ort_setup=... ort_run=...
```

- `fps`：该通道完成后处理并回调的 FPS。
- `decode_q`：从 Pipeline 入队到 PreprocessStage 接收的等待。
- `pre_wait`：前处理输入队列等待。
- `pre`：OpenCL 前处理耗时。
- `infer_q`：ready 队列等待可用 Session 的时间。
- `sess_idle`：该 Session 上一次完成到本次开始的空闲时间。
- `run_active`：本次 Run 开始时的并发推理数。
- `infer`：ORT tensor setup + `Session::Run` 总耗时。
- `ort_setup`：创建/绑定 ORT tensor 的耗时。
- `ort_run`：`Session::Run` 耗时。
- `out_copy`：输出复制耗时；固定输出槽路径应为 0。
- `post`：阈值过滤、NMS 和坐标还原耗时。
- `total`：各阶段累计端到端时延。
- `det`：当前帧最终检测框数量。

12 路总推理 FPS 应对 12 个通道最新的 `PERF fps` 求和，不能使用解码帧率代替。

## DDR 带宽实测

`/root/ddr_bw` 是 DDR 计数工具，不是压力发生器。K3 版本按 DDRC port
统计，port 0 包含本程序的 VPU 解码和 GPU OpenCL 前处理流量；同一次
`-p 0` 采样还会输出所有 port 的 `Total BW`。

### 12 路全模型对比

本次数据为 16 个模型在相同条件下的 12 路实测结果：

- 测试日期：2026-08-21。
- 板卡：SpacemiT K3 CoM260，Bianbu Linux 6.18.3。
- 程序：`/root/release/test/yolo-demo/build/yolo-demo`。
- 模型：项目当前支持的 16 个量化 ONNX 模型。
- 负载：12 路，8 个 ORT Session，每 Session 1 个 EP 线程；每组测试前确认 8 个 TCM 块可用。
- 视频源：7 个 H.264/YUV420P 文件循环复用，分辨率为 1920×1080 或 1920×1200。
- 数据链路：VPU 输出 640×360 NV12；GPU 输出 640×640 RGB FP32 NCHW。
- 显示模式：`display.mode: stats`，不上传视频纹理；解码和算法目标均为 25 FPS。
- 采样：模型和 12 个通道全部进入稳态后，每秒采样一次，丢弃 `ddr_bw` 首笔读数。

程序运行稳定后执行：

```bash
/root/ddr_bw -p 0 -t 1000
```

| 模型 | 视频源（分辨率/格式） | VPU+GPU 带宽 | DDR 总带宽 | 平均每路帧率 | 总帧率 |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2438.97 MB/s | 21716.34 MB/s | 11.19 FPS | 134.29 FPS |
| YOLOv8s | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2137.83 MB/s | 20712.64 MB/s | 6.48 FPS | 77.74 FPS |
| YOLOv8m | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 1947.73 MB/s | 18988.03 MB/s | 3.27 FPS | 39.23 FPS |
| YOLOv11n | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2289.96 MB/s | 19085.08 MB/s | 8.48 FPS | 101.81 FPS |
| YOLOv11s | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2083.27 MB/s | 19678.14 MB/s | 5.28 FPS | 63.38 FPS |
| YOLOv12n | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2077.22 MB/s | 18389.45 MB/s | 5.06 FPS | 60.76 FPS |
| YOLO26n | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2304.99 MB/s | 18774.13 MB/s | 8.68 FPS | 104.18 FPS |
| YOLOv5n | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2445.23 MB/s | 20476.51 MB/s | 11.28 FPS | 135.35 FPS |
| YOLOv5s | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2171.69 MB/s | 20613.31 MB/s | 6.87 FPS | 82.46 FPS |
| YOLOv5n-face | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2033.63 MB/s | 21465.51 MB/s | 4.83 FPS | 57.90 FPS |
| YOLOv5-gesture | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2262.16 MB/s | 18901.93 MB/s | 8.11 FPS | 97.33 FPS |
| YOLOv8-fire | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2129.87 MB/s | 19231.10 MB/s | 6.01 FPS | 72.06 FPS |
| YOLOv8n-seg | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2245.16 MB/s | 19178.61 MB/s | 8.21 FPS | 98.56 FPS |
| YOLOv8s-seg | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2053.98 MB/s | 19468.00 MB/s | 4.86 FPS | 58.29 FPS |
| YOLOv8n-pose | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2308.58 MB/s | 21477.32 MB/s | 9.32 FPS | 111.78 FPS |
| YOLOv8s-pose | 1920×1080/1200，H.264 YUV420P；VPU 输出 640×360 NV12 | 2106.10 MB/s | 21119.24 MB/s | 5.80 FPS | 69.59 FPS |

`VPU+GPU 带宽` 为 port 0 的 `Read+Write` 平均值，`DDR 总带宽` 为全部
port 的 `Total BW` 平均值。FPS 与带宽使用同一时间窗口；先分别计算每个
通道在窗口内的平均 FPS，再以 12 路均值作为“平均每路帧率”，12 路均值
之和作为“总帧率”。各模型得到 15 个有效带宽样本，每个通道得到
15～19 个有效 FPS 样本。

`DDR 总带宽` 是采样窗口内所有 DDR port 的实际总流量，不是 DDR 理论峰值；
其中还包含 X100/A100、CPU 和其他系统流量。此表使用 `stats` 模式，不能与
开启视频显示、包含 OpenGL 纹理上传的结果直接比较。

> 注意：工具只能按 port 统计，不能进一步拆分同一 port 内的 VPU 与 GPU
> 单独带宽。因此这里的“VPU+GPU 占用带宽”采用 port 0 汇总口径；如果同一
> port 上同时运行其他负载，结果也会包含这些流量。

查看全部 port 或单独观察经 CCI 的 X100/A100 流量：

```bash
/root/ddr_bw -p all -t 1000
/root/ddr_bw -p 4   -t 1000
```

正式对比不同分辨率、格式或路数时，应保持模型、帧率、显示模式、DDR/GPU
频率和采样时长一致，并始终丢弃第一笔读数。

## 测试

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

当前单元测试覆盖：

- `frame_rate_limiter_test`：显示限帧及不补发 burst。
- `preprocess_scheduler_test`：前处理跳过满队列通道并保持轮询公平。

测试不覆盖真实 MPP、OpenCL、SpaceMIT EP 和 GUI；这些需要在 K3 板上做集成验证。

## 常见问题

### 找不到模型

确认 `model.cache_dir` 与模型相对路径组合后存在，例如：

```text
/usr/share/yolo-demo/yolov8/yolov8n.q.onnx
```

### OpenCL 初始化失败

确认 GPU OpenCL 驱动支持：

- `clImportMemoryARM`
- external memory acquire/release
- NV12 dma-buf import

### GUI 无法连接 Wayland

确认 `WAYLAND_DISPLAY`、`XDG_RUNTIME_DIR` 和 DBus 地址属于当前登录桌面用户。

### MPP 打印多个 `/dev/videoX is not a M2M device`

MPP 会扫描视频节点。只要后续找到有效解码设备并成功创建 VDEC channel，这类扫描日志不一定表示启动失败。

### 如何判断推理吞吐是否异常

推理吞吐低于解码帧率本身不是异常。`decoded_fps` 表示 VDEC 持续产出帧的
速率，`PERF fps` 表示完成前处理、推理和后处理的速率，两者受不同资源限制。
多路场景中，模型计算能力通常低于全部视频的解码总帧率；latest-only 队列会
主动丢弃过期帧，避免为了逐帧推理而累积延迟。

当 `infer_fps < decode_fps` 时，算法通路还会按 `infer_stride` 主动抽帧，
此时推理 FPS 更低是配置的预期行为。当模型足够轻、计算资源充足且
`infer_stride=1` 时，推理 FPS 可以接近解码 FPS，但这不是必须满足的条件。

判断异常时，应把 12 路 `PERF fps` 求和，与上文相同模型、路数、Session、
显示模式和频率配置下的实测总帧率比较，而不是直接与解码帧率比较。如果实际
吞吐明显低于同配置基线，再依次检查：

1. `alg_in_fps` 和 `infer_stride` 是否符合 `decode_fps`、`infer_fps` 配置。
2. `run_active` 是否接近 `num_sessions`，以及 `infer_q` 是否持续较高。
3. GPU 前处理耗时 `pre` 或模型执行耗时 `ort_run` 是否明显升高。
4. port 0 与 port 4 是否出现带宽竞争。
5. TCM 是否被其他进程占用。
6. AXI、CCI、A100 和 DDR 时钟是否与基线测试配置一致。
