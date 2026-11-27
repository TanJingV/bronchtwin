# BronchTwin 0.1.0

双段连续体支气管机器人控制、数字孪生仿真与手术导航平台。系统保留经验证的 MuJoCo V1 双段腱驱动力学、接触求解与自动导航控制律，结合 Blender EEVEE 实时黏膜光学渲染与高分屏自适应医疗仪器级 PyQt5 工作台，支持纯仿真评测、视觉腔道分割、VLA 示教采集及 Trio 实机硬件在环同步。

---

## 快速启动

### Windows 桌面端

双击项目根目录的 **`BronchTwin.exe`** 即可启动；也可在终端激活环境后运行：

```powershell
conda activate Bronchoscope
python launch.py
```

启动后在模式选择页选择「**MuJoCo 数字孪生仿真**」或「**真实硬件介入环境**」。仿真模式下将同时打开 **BronchTwin 主工作台** 与 **Blender 实时三维孪生视窗**（左侧全景三维解剖与导管形态、右上原生内窥镜、右下紧凑双段罗盘与按键面板）。详见 [原生 Blender 控制区说明](docs/native_workspace.md) 与 [工作台界面说明](docs/workbench_ui.md)。

常用命令行参数：

```powershell
python launch.py --classic   # 回退至原 V1 模型与原生 MuJoCo 渲染视图
python launch.py --training  # 打开 PPO / VLA 训练与策略评估控制中心
python launch.py --check     # 只读自检引擎指纹、模型完整性、Python 依赖与 Blender 路径（不连接硬件）
```

使用 `BronchTwin.exe` 时可通过 `--python "<path>\python.exe"` 显式指定 Python 3.12 解释器；若系统未自动识别 Blender 安装位置，可设置环境变量：

```powershell
$env:BLENDER_EXE = 'D:\Program Files\Blender Foundation\Blender 5.0\blender.exe'
python launch.py
```

### 新环境安装

需要 Windows x64、64 位 Python 3.12、Blender（推荐 5.0+ LTS）及支持 OpenGL 3.2+ / CUDA 的显卡驱动：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Python python
```

Linux 服务器端部署与远程 GPU 渲染说明见 [Linux 服务器部署说明](docs/linux_server.md)。

---

## 键盘与双段罗盘操作

当 Blender 孪生视窗获得焦点时，支持键盘与鼠标罗盘共享控制：

| 按键 | 功能说明 |
| :--- | :--- |
| `W` / `S` / `A` / `D` | 近端段（Section 1）罗盘上 / 下 / 左 / 右弯曲 |
| `I` / `K` / `J` / `L` | 远端段（Section 2）罗盘上 / 下 / 左 / 右弯曲 |
| `↑` / `↓` | 导轨进给推进 / 回撤 |
| `E` | 双段罗盘回中并停止进给 |
| `R` | 触发机器人整体位姿与关节安全复位 |

鼠标拖拽罗盘优先于键盘输入；自动导航运行或切换至 XInput 手柄模式时自动屏蔽键盘运动指令，窗口失焦或通信超时自动释放瞬态按键。

---

## 系统架构要点

- **独立进程物理与轻量镜像同步**：物理步进、接触保护与呼吸运动运行于独立子进程（自动导航固定 `2 ms` 物理步长、`4 ms` 控制周期）；GUI 主进程仅执行最小运动学镜像与跨标签页惰性渲染。
- **Blender 实时黏膜渲染与共享内存图传**：内窥镜以 `480×480` 正方形等比回传至工作台，帧元数据与产生该帧的物理状态快照严格对齐（复位前的旧代帧自动丢弃）。黏膜材质细节见 [内壁渲染说明](docs/mucosa_rendering.md)。
- **定制物理引擎校验**：随包附带经稀疏分解修复与刚柔缓存加速的定制 **MuJoCo 4.0.0** 引擎（`runtime/engine/`），启动时自动核验二进制 SHA-256 指纹，与外部环境隔离。接触与回中响应特性详见 [接触性能说明](docs/contact_performance.md)、[双段回位响应说明](docs/return_response.md) 及 [导航性能说明](docs/navigation_performance.md)。
- **无损异步数据记录**：四路同步视频（真实/仿真内窥镜、虚拟内窥镜、全景视图、控制面板）、分割掩膜视频与 VLA 多模态数据集均通过后台队列异步编码落盘，运行期生成的日志与录制数据自动存放于 `data/` 目录。

---

## 目录结构

| 路径 | 说明 |
| :--- | :--- |
| `BronchTwin.exe`、`launch.py`、`setup.ps1` | Windows 桌面启动器、跨平台统一入口与环境初始化脚本 |
| `integration/` | 工作台与 Blender 会话生命周期管理、共享内存图像通道与控制桥接 |
| `blender_live/` | Blender 实时三维场景导出、黏膜材质、原生双罗盘面板与 GPU 帧输出 |
| `mujoco_desktop_system/window/` | PyQt5 五页精密工作台、三维解剖分段识别、配准规划、自动导航与实机同步 |
| `mujoco_desktop_system/UI/` | 启动加载器与 PPO / VLA 训练控制中心 |
| `mujoco_desktop_system/runtime_v2/` | 独立物理子进程、双端通信协议与快照同步客户端 |
| `mujoco_desktop_system/two_segment_tdcr_opencr/` | 双段连续体腱驱运动学、接触稳定化与任务空间雅可比控制器 |
| `mujoco_desktop_system/meshes/` | 正式仿真模型 `bronchtwin.xml`、经典回退模型与 STL 几何资产 |
| `mujoco_desktop_system/models/` | 支气管腔道实时分割 U-Net 预训练权重 |
| `mujoco_desktop_system/agent_nav/` | Gym 强化学习环境、PPO 训练与 VLA 数据采集/推理模块 |
| `config/` | 相机/罗盘/实机同步标定配置、UI 偏好与高分屏控件图标资源 |
| `runtime/engine/` | 随项目发布的定制 MuJoCo 4.0.0 引擎、源码补丁及开源许可证 |
| `tools/install_linux_engine.py` | Linux x86_64 原生定制引擎打包部署工具 |
| `docs/` | 部署、界面、渲染、接触与导航技术文档 |
| `release_manifest.json` | 发布包全量静态文件字节数与 SHA-256 校验清单 |
