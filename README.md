# yolo-demo

多路视频 YOLO 实时推理演示程序，面向 SpacemiT（进迭时空）RISC-V 平台。基于 Qt5 构建图形界面，使用平台硬件解码（MPP/VPU）、GPU OpenCL 前处理与 ONNX Runtime + SpaceMIT EP 推理，支持 4/9/12 路网格显示、模型热切换与性能统计。

## 项目说明

- **多路输入**：支持 RTSP 流与本地视频文件（mp4/ts/flv），本地文件自动循环播放。
- **网格显示**：可在 4 / 9 / 12 路布局间切换，每路独立解码与渲染。
- **硬件加速**：MPP 硬解码输出 NV12 dmabuf；OpenCL 在 GPU 上做 NV12→letterbox→归一化前处理；ONNX Runtime 配合 `SpaceMITExecutionProvider` 推理。
- **解码 / 算法双通路解耦**：显示通路按源帧率刷新，算法通路按 `infer_fps` 降频，互不阻塞。
- **模型管理**：枚举本地缓存模型、检查下载状态、运行时热切换。
- **可配置**：前处理、后处理（NMS、类别过滤、跟踪）、显示与性能参数全部通过 YAML 配置。

## 项目结构

```
yolo-demo/
├── CMakeLists.txt              # 构建配置
├── configs/
│   └── default.yaml            # 默认运行配置（安装到 /usr/share/yolo-demo/configs）
├── assets/
│   ├── 1-1.mp4                 # 示例视频
│   └── yolov8/yolov8n.q.onnx   # 量化后的 YOLOv8n 模型
├── resources/
│   ├── resources.qrc           # Qt 资源清单
│   └── styles/main.qss         # 界面样式表
├── debian/                     # Debian 打包配置
└── src/
    ├── main.cpp                # 入口：命令行解析、元类型注册、启动
    ├── app/
    │   ├── application.{h,cpp} # 应用生命周期，协调各组件
    │   └── config.{h,cpp}      # YAML 配置加载与数据结构
    ├── core/
    │   ├── pipeline.{h,cpp}          # 单路管道：解码 → 显示/算法分流
    │   ├── pipeline_manager.{h,cpp}  # 多路管道与三级流水线（解码/前处理/推理）调度
    │   ├── inference_worker.{h,cpp}  # 推理提交与异步后处理
    │   ├── model_manager.{h,cpp}     # 模型枚举、缓存检查、热切换
    │   ├── file_source.{h,cpp}       # 本地文件解码与循环
    │   └── yuv_frame.h               # NV12 帧封装
    ├── ui/
    │   ├── main_window.{h,cpp}       # 主窗口
    │   ├── video_grid.{h,cpp}        # 视频网格布局
    │   ├── gl_video_widget.{h,cpp}   # OpenGL YUV 渲染 + 检测框 OSD
    │   ├── control_panel.{h,cpp}     # 控制面板（布局/模型/启停）
    │   └── stats_panel.{h,cpp}       # 性能统计面板
    └── utils/
        ├── nv12_opencl_preprocessor.{h,cpp}  # GPU OpenCL 前处理
        └── logger.{h,cpp}                    # 日志
```

## 数据流

整体采用**三级流水线**，解码、前处理、推理逐级解耦，两级中间队列深度均为 1（新帧替换旧帧，保证下游始终拿到最新帧）。

```
RTSP / 文件
    │  (MPP / VPU 硬解码)
    ▼
解码线程  Pipeline::onFrame
    ├──────────────► displayFrameReady ──► gl_video_widget（每帧，按源帧率显示 NV12 底图）
    │
    └─ 按 infer_fps 降频 ──► channelQueues_[ch]（每通道 NV12 输入，深度1）
                                  │
                                  ▼
            每通道一个前处理线程  preprocessLoop(ch)
                NV12 dmabuf ──(OpenCL)──► letterbox → 归一化 → CHW 张量（克隆到堆，随即释放 CMA 槽）
                                  │
                                  ▼
                          readyQueues_[ch]（每通道就绪张量，深度1）
                                  │
                                  ▼
            推理线程  inferLoop（N 个 ORT Session 共享轮询游标，跨通道平均取帧）
                ONNX Runtime + SpaceMIT EP → 模型输出张量
                                  │
                                  ▼
            后处理线程  InferenceWorker::postLoop
                解析 → 置信度过滤 → NMS → 坐标逆变换（letterbox 还原）→ 最小框/类别过滤 →（可选跟踪）
                                  │
                                  ▼
                          detectionsReady ──► gl_video_widget（检测框 OSD 叠加）
                          statsUpdated    ──► stats_panel（FPS / 检测数 / 时延）
```

关键点：
- **显示通路**每帧发射，不做前处理，保证画面流畅按源帧率刷新。
- **算法通路**按 `stride = decode_fps / infer_fps` 降频，只对被选中帧做前处理与推理。
- 前处理在 GPU（OpenCL）执行，每路一个独立线程；推理由 `num_sessions` 个 Session 并行，需满足 `num_sessions * intra_threads ≤ 8`（TCM 块数）。

## 编译

### 1. 安装依赖

```bash
sudo apt install k3x-cam
sudo apt install -y opencl-headers ocl-icd-opencl-dev
sudo apt install libqt5opengl5-dev
```

### 2. 安装 MPP（媒体处理平台 / 硬件解码）

```bash
# 下载代码
git clone https://github.com/spacemit-com/mpp.git
cd mpp

# 安装构建依赖并打包
sudo apt build-dep .
dpkg-buildpackage -us -uc -b

# 安装生成的 deb 包
sudo dpkg -i ../mpp2_1.0.0_riscv64.deb
```

### 3. 编译 yolo-demo

```bash
# 下载代码
git clone https://gitlab.dc.com:8443/bianbu/ai/yolo-demo.git
cd yolo-demo

# 安装构建依赖并打包
sudo apt build-dep .
dpkg-buildpackage -us -uc -b
```

构建产物为上级目录中的 `yolo-demo_*.deb`，可通过 `sudo dpkg -i ../yolo-demo_*.deb` 安装。

## 运行

程序默认加载配置文件 `/usr/share/yolo-demo/configs/default.yaml`。

运行前需准备模型与示例视频：

```bash
# 拷贝模型到缓存目录
mkdir -p ~/.cache/models/vision/yolov8
cp yolo-demo/assets/yolov8/yolov8n.q.onnx ~/.cache/models/vision/yolov8/

# 拷贝示例视频到 /root（与 default.yaml 中的源路径一致）
cp yolo-demo/assets/1-1.mp4 /root/
```

启动程序：

```bash
yolo-demo
```

### 命令行选项

| 选项 | 说明 | 默认值 |
| --- | --- | --- |
| `-c, --config <path>` | 指定配置文件路径 | `/usr/share/yolo-demo/configs/default.yaml` |
| `-l, --layout <num>` | 网格布局路数：4 / 9 / 12 | 取自配置文件 |
| `-m, --model <id>` | 模型 ID（如 `yolov8n`、`yolov11s`） | 取自配置文件 |

示例：

```bash
yolo-demo -c /path/to/custom.yaml -l 9 -m yolov8n
```

### 环境变量

- `YOLO_AUTOSTART=1`：启动后自动开跑（无需点击「开始」），适用于无界面 / SSH / 纯统计场景。

### 配置说明

`default.yaml` 主要配置段：

- `streams`：网格布局路数与各路视频源（RTSP URL 或本地文件路径）。
- `model`：默认模型 ID、配置目录、缓存目录、置信度与 IoU 阈值。
- `inference`：推理线程数、并行 Session 数、降频帧率 `infer_fps`、队列深度等。
- `preprocess`：模型输入尺寸、像素格式、归一化、letterbox 参数。
- `postprocess`：NMS 类型、最大检测数、最小框尺寸、类别过滤、目标跟踪。
- `display`：显示模式、FPS 叠加、检测框样式。
- `performance`：解码帧率、UI 刷新帧率、统计刷新间隔。
