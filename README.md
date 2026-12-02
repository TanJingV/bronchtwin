# BronchTwin 2.1.0

**双段连续体支气管机器人控制、肺部 CT 全自动三维重建与数字孪生导航平台**

`Python 3.12` · `Custom MuJoCo 4.0.0` · `Blender 5.0+ EEVEE` · `ATM'26 3D nnU-Net` · `PyQt5 High-DPI Workbench` · `Trio & NDI Hardware-in-the-Loop`

BronchTwin 面向经自然腔道双段腱驱连续体支气管镜介入机器人，打通了**「临床胸部 CT 自动三维建模 → 高保真多物理场接触仿真 → Blender 实时湿润黏膜光学渲染 → GPU 实时视觉腔道分割 → 五输入协调自主导航 → VLA 多模态示教与 Trio 实机同步」**的完整闭环工作流。

![BronchTwin 2.1.0 主工作台总览](docs/media/workbench_overview.png)

> **主工作台实机画面**：左侧为纯白高对比度三维支气管树、中心线规划路径与连续体导管实时位姿；右上双视窗以 `480×480`（`1:1` 光学比例）同步呈现 **VTK 虚拟内窥镜**与 **Blender EEVEE 湿润黏膜内窥镜**并实时监测帧率（FPS）；右下实时绘制近端段（`M1–M3`）、远端段（`M4–M6`）六根主动腱与导轨进给轴（`Feed`）的位移响应曲线。

---

## 核心功能与动态演示

### 1. 全自动零调参肺部 CT 三维仿真建模（v2.1.0 新增）

内置统一的**物理—深度学习混合隐式重建管线**，原生支持临床薄/厚层 DICOM 序列、NIfTI（`.nii` / `.nii.gz`）、NRRD（`.nrrd`）及开放空气离体肺标本 CT。无需手动调节 HU 阈值，一键生成可直接用于 MuJoCo 接触仿真与路径规划的完整三维模型包：

![肺部 CT 轴位断层与三维气道中心线重建演示](docs/media/ct_3d_reconstruction_demo.gif)

- **三维各向异性保边恢复与多模态适配**：GPU 加速 3D Perona-Malik 各向异性扩散在约 `0.15 s` 内滤除锐利肺核量子条纹与金属伪影，自动剥离离体标本扫描床架并重构虚拟纵隔边界。
- **双折集成 ATM'26 3D `nnU-Net` + 20 类解剖肺段识别**：离线内置预训练连续性支气管树分割网络与主气管/`RB1–RB10`/`LB1+2–LB10` 肺段语义识别网络。
- **亚体素隐式距离场（SDF）与同轴零折角配准**：Huber IRLS 鲁棒拟合胸腔直气管轴线，自动对准机器人 Home 入口（`[4.80, -95.00, 40.64] mm`），提取**闭合零坏边（`bad_edges = 0`）双流形碰撞网格**、平滑黏膜视觉网格与无环 IGES 中心线拓扑树。

![肺部 CT 三维仿真建模交互工作台](docs/media/ct_modeling_dialog.png)

> 详见技术说明：[肺部 CT 扫描三维仿真建模与中心线规划说明](docs/ct_reconstruction.md)

---

### 2. 五输入协调支气管自主导航与呼吸运动驻留

仿真引擎运行于独立物理子进程（自动导航固定 `2 ms` 物理步长、`4 ms` 控制周期），联合求解**近端双轴弯曲、远端双轴弯曲与导轨进给**五路控制输入，在 `15 次/分` 动态肺呼吸工况下沿规划中心线平滑穿行多级分叉并完成靶点驻留：

![双段连续体机器人支气管自主导航实时演示](docs/media/auto_navigation_demo.gif)

- **折返支路双段协同与沿壁顺滑通行**：实时联合评估主动段基部、段间交界与尖端相对前方路径的几何余量；区分平直沿壁滑行与大曲率转向顶壁工况，遇受载阻滞自动执行微回撤脱困。
- **高精度接触止振与末端呼吸补偿**：接触与驻留阶段自动将 `CG` 求解容差收紧至 `1e-14`（必要时瞬态切换 `Newton` 回退），到达 `3 mm` 靶点容差圈后锁定主动腱长并由进给轴补偿呼吸平移。

> 详见技术说明：[仿真自动导航控制说明](docs/navigation_performance.md) · [接触求解与薄壳网格说明](docs/contact_performance.md) · [双段回中动态响应说明](docs/return_response.md)

---

### 3. Blender 湿润黏膜实时光学渲染与 CUDA U-Net 腔道分割

双窗口协同架构通过操作系统共享内存高速回传 `480×480` 正方形内窥镜图像，帧元数据与产生该画面的物理状态代次严格绑定；内置 CUDA Tensor Core 半精度（`FP16`）U-Net 实时分割管腔开口并追踪目标分叉质心：

![Blender 湿润黏膜渲染、CUDA U-Net 实时腔道分割与 VTK 虚拟视角同步演示](docs/media/mucosa_segmentation_demo.gif)

- **双层组织—液膜着色与随动双光源**：合成黏膜底色贴图采用物体局部坐标盒投影随肺呼吸固连运动，表层液膜（`IOR 1.333`）继承 `0.1 mm` 微法线纹理呈现临床级湿润细纹高光，近壁自适应曝光抑制贴壁过曝。
- **多路异步无损数据采集**：四路同步视频（实际内窥镜、虚拟内窥镜、全景三维、双罗盘面板）、分割掩膜视频及 VLA 多模态示教轨迹均由后台单消费者队列异步落盘，主界面零卡顿。

> 详见技术说明：[支气管内壁黏膜光学渲染说明](docs/mucosa_rendering.md) · [主工作台与原生 Blender 双窗口协同说明](docs/native_workspace.md)

---

### 4. 医疗仪器级双主题与中/英实时热切换工作台

工作台内置**「医疗精密白（Clinical Precision Light）」**与**「阳极氧化钛灰（Anodized Titanium）」**两套高分屏自适应主题，支持运行期无重启实时切换界面语言（中文 / English）与字号密度，自动适配 `1366×900` 至 `4K` 多级 DPI 显示屏：

![医疗精密白与阳极氧化钛灰双主题及中英文无损热切换对比](docs/media/dual_theme_bilingual.png)

> 详见技术说明：[工作台界面与交互架构说明](docs/workbench_ui.md)

---

## 系统多进程协同架构

```mermaid
flowchart LR
    subgraph CT["1. 临床/动物 CT 重建管线"]
        DICOM["DICOM / NIfTI / NRRD"] --> ATM["ATM'26 3D nnU-Net + SDF"]
        ATM --> PKG["闭合流形 STL + IGES 中心线 + XML"]
    end

    subgraph SIM["2. 独立物理与实时光学孪生"]
        PKG --> MJ["定制 MuJoCo 4.0.0 物理子进程<br/>(2ms 接触积分 / 4ms 控制边界)"]
        MJ <-->|"UDP 状态/输入"| BL["原生 Blender EEVEE 孪生视窗<br/>(湿润黏膜渲染 + 原生双罗盘)"]
    end

    subgraph UI["3. PyQt5 精密导航工作台"]
        BL -->|"SharedMemory 480×480"| WB["双路 1:1 内窥镜 + 3D 解剖视窗"]
        WB --> UNET["CUDA FP16 U-Net 实时腔道分割"]
        MJ <-->|"快照同步 / 五输入导航给定"| WB
        WB --> REC["AsyncDiskQueue 异步多模态录制<br/>(四路视频 / VLA 数据集)"]
    end

    subgraph HIL["4. 实机硬件在环接口"]
        WB <-->|"TCP / 运动学映射"| TRIO["Trio 多轴运动控制器"]
        NDI["NDI Aurora 电磁定位仪"] --> WB
    end
```

---

## 快速启动与环境部署

### 1. Windows 桌面端启动

双击项目根目录的 **`BronchTwin.exe`** 即可启动；也可在终端激活 `Python 3.12` 环境后运行：

```powershell
conda activate Bronchoscope
python launch.py
```

启动后可在引导窗口直接点击 **「CT 生成 3D 模型…」** 重建个体化气道，或选择 **「MuJoCo 数字孪生仿真」** / **「真实硬件介入环境」** 进入主工作台。

常用命令行参数：

```powershell
python launch.py --classic   # 回退至原 V1 经典模型与原生 MuJoCo 渲染视图
python launch.py --training  # 打开 PPO 强化学习 / VLA 策略训练与评估控制中心
python launch.py --check     # 只读自检内置引擎 SHA-256 指纹、模型完整性、依赖与 Blender 路径（不连接硬件）
```

使用 `BronchTwin.exe` 时可通过 `--python "<path>\python.exe"` 指定解释器路径；若系统未自动检出 Blender 安装位置，可配置环境变量：

```powershell
$env:BLENDER_EXE = 'D:\Program Files\Blender Foundation\Blender 5.0\blender.exe'
python launch.py
```

### 2. 新环境一键安装

系统要求：**Windows x64**（或 **Linux x86_64**）、64 位 **Python 3.12**、**Blender 5.0+ LTS** 及支持 OpenGL 3.2+ / CUDA 的 NVIDIA 显卡驱动：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Python python
```

Linux 服务器端部署、定制引擎编译打包与 VirtualGL/EGL 远程硬件加速说明详见 [Linux 服务器部署与运行说明](docs/linux_server.md)。

---

## 键盘与双段罗盘操控说明

当原生 Blender 孪生视窗处于激活状态时，支持鼠标拖拽双段罗盘（右键切换角度保持 `Hold`）与键盘共享操控：

| 按键 / 操作 | 功能说明 |
| :--- | :--- |
| `W` / `S` / `A` / `D` | 近端主动段（Section 1）罗盘上 / 下 / 左 / 右弯曲 |
| `I` / `K` / `J` / `L` | 远端主动段（Section 2）罗盘上 / 下 / 左 / 右弯曲 |
| `↑` / `↓` 或 `ADVANCE` / `RETRACT` | 导轨进给推进 / 回撤（松开即停） |
| `E` | 双段罗盘平滑回中并停止进给 |
| `R` | 触发机器人整体位姿与关节安全复位 |

> **控制权安全仲裁**：鼠标拖拽优先于键盘瞬态输入；当自主导航、XInput 手柄或实机归零流程接管控制权时自动屏蔽手动键鼠运动输入，窗口失焦或通信超时自动释放瞬态按键。

---

## 项目目录结构

| 路径 | 说明 |
| :--- | :--- |
| `BronchTwin.exe`、`launch.py`、`setup.ps1`、`VERSION` | Windows 桌面启动器（`2.1.0`）、跨平台统一引导入口与自动化安装脚本 |
| `mujoco_desktop_system/window/` | PyQt5 五页工作台、CT 三维气道隐式重建（`ct_reconstruction.py` / `ct_dl_segmentation.py`）、解剖肺段识别、中心线规划、自主导航与 Trio 实机同步 |
| `mujoco_desktop_system/runtime_v2/` | 独立物理子进程、双端通信协议与轻量级运动学镜像客户端 |
| `mujoco_desktop_system/two_segment_tdcr_opencr/` | 双段连续体腱驱运动学、接触稳定化与五输入协调任务雅可比控制器 |
| `mujoco_desktop_system/UI/` | 启动模型装载器与 PPO / VLA 策略训练评估控制中心 |
| `mujoco_desktop_system/agent_nav/` | Gym 强化学习支气管导航环境、PPO 训练与 VLA 多模态示教推理模块 |
| `mujoco_desktop_system/meshes/` | 平台内置标准双肺支气管模型 `bronchtwin.xml`、经典回退模型与几何资产 |
| `mujoco_desktop_system/models/` | 支气管腔道实时分割 U-Net 预训练网络权重 |
| `blender_live/` | Blender 实时三维场景导出、湿润黏膜着色器、原生双罗盘控制区与 GPU 帧输出 |
| `integration/` | 主工作台与 Blender 会话生命周期管理、共享内存图像通道及输入桥接 |
| `runtime/engine/` | 随项目发布的定制 **MuJoCo 4.0.0** 引擎二进制、上游补丁与开源许可证 |
| `config/` | 相机/罗盘/实机同步标定参数、UI 主题语言偏好与高分屏矢量图标资源 |
| `data/` | 离线 ATM'26 三维分割权重（`pretrained_models/atm26/`）、肺部 CT 数据集（`ct_scans/`）及运行期输出目录 |
| `tools/install_linux_engine.py` | Linux x86_64 原生定制 MuJoCo 引擎绑定打包校验工具 |
| `docs/`（含 `docs/media/`） | 系统各模块技术架构文档与实机功能演示动图/高清截图 |
| `release_manifest.json` | `2.1.0` 发布包受控静态文件字节数与 SHA-256 完整性校验清单 |
