# BronchTwin 0.1.0

支气管机器人整合候选版：保留 MuJoCo V1 工作台、双段罗盘、控制与接触计算，使用现有 Blender 场景、平滑管体及材质显示整体视图和内窥镜画面。键盘与罗盘共用 V1 控制逻辑。两个来源项目保持原样，本目录可独立运行。

## 启动

本机直接双击 **BronchTwin.exe**。也可在本目录运行：

```powershell
conda activate Bronchoscope
python launch.py
```

启动后选择仿真环境。原工作台负责控制、标定、导航和数据处理；Blender 窗口显示整体及内窥镜视图，原工作台的内窥镜显示也接收同一 Blender 图像。首帧需要几秒初始化。

内窥镜由 Blender 直接渲染为 480×480，与主界面的“虚拟视角”同尺寸正方形显示，罗盘小预览为 240×240。纵向视场角保持，横向视场按正方形投影计算，不拉伸图像或补黑条；Blender 自身的相机框也使用相同比例。导航标记跟随实际图像区域，外接相机仍使用原始比例。曲线读数和图例统一显示 Motor 1–6，进给通道显示 Feed。

```powershell
python launch.py --classic   # 回退到原 V1 模型、控制与 MuJoCo 显示
python launch.py --training  # 原训练控制中心，默认使用整合模型
python launch.py --check     # 检查引擎、模型、依赖和 Blender 路径，不连接硬件
```

EXE 可用 `--python "D:\anaconda3\envs\Bronchoscope\python.exe"` 指定解释器。Blender 自动从 PATH 和安装登记信息查找；本机测试使用 Blender 5.2.2 LTS。未能自动找到时：

```powershell
$env:BLENDER_EXE = 'D:\Program Files (x86)\Blender\blender.exe'
python launch.py
```

新电脑需要 Windows x64、Python 3.12、Blender 及支持 OpenGL 的显卡驱动。安装 Python 依赖使用 `powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Python python`；该脚本不安装 Blender。整个项目一起复制，虚拟环境在新电脑重建。

## 键盘和罗盘

在 Blender 窗口获得焦点后操作：

| 输入 | 操作 |
| --- | --- |
| W / S / A / D | 近端罗盘上 / 下 / 左 / 右 |
| I / K / J / L | 远端罗盘上 / 下 / 左 / 右 |
| ↑ / ↓ | 进给 / 回撤 |
| E | 双段罗盘回中并停止进给 |
| R | 调用原工作台的机器人复位 |

键盘改变原罗盘的归一化目标，再由 V1 控制器转换为腱绳指令；不另建一套弯曲模型。近端与远端的限幅和映射沿用 V1，手动回中增加有界恢复控制。松键是否回中遵循罗盘的“保持”设置；进给松键停止。鼠标拖动罗盘优先，自动导航或手柄控制时不接收键盘运动指令。失去焦点或通信超时会释放键盘输入。Blender 原来的独立 Tip/Shape/Motor 控制模式不再切换控制器。

关闭工作台会清理本次启动的物理和 Blender 子进程。单独关闭 Blender 时运动保持，重新打开仿真后继续。

## 整合内容

- **控制与物理**：复用 V1 原控制器、套管连续性约束、1 mm 内缩镜头、接触力、呼吸运动及自动导航接口。物理由单独进程运行；显示侧只同步状态，不重复推进物理。
- **场景**：保留 V1 机器人与完整 151,060 面显示网格。碰撞内表面从完整模型重建为 25,000 面，匹配 0.25 mm 偏移与碰撞半径，减少原 3.5 mm 厚偏移对窄区域的几何侵入。肺部沿插入轴平移 50 mm，复位和呼吸不会消除该偏移；起始镜头在入口外侧看向入口。
- **画面**：Blender 使用 GPU 渲染，RGB 通过共享内存回传。内窥镜 480×480、概览 640×480，状态与界面更新目标 60 Hz，物理独立运行。正常导航仅连续回传内窥镜；概览在首次/复位时回传快照，录像时以目标 15 Hz 连续回传。Blender 窗口中的概览照常更新。目标频率不是实测帧率。辅助罗盘面板（含小预览）和旧总览以15Hz绘制，操作变化即时绘制；主界面内窥镜按新图像刷新。
- **黏膜外观**：中性白光、淡粉色底材、细血管与组织微纹理，湿润层保留局部高光。血管保留较深颜色和较长主干，按反馈减少密集细分支；显示法线分离消除折返面的黑三角，不改碰撞形状。首轮材质固定视角短测帧率成本约3%–7%。详见[内壁渲染记录](docs/mucosa_rendering.md)。
- **数据**：图像附带会话、帧号、仿真时间和相机位姿，并与产生该图像的物理快照匹配；复位前的旧帧丢弃。VLA 记录保留对应帧状态及已执行控制。现有分割/配准处理仍是异步流程，明确记录 `processing_outputs_synchronized=false`。
- **原功能**：保留标定、规划、自动导航、录像回放、实机接口及 PPO/VLA 入口。标定点选暂时打开原 MuJoCo 标定视图；正常仿真使用 Blender。Gym 的 RGB 接口返回 Blender 图像，纯物理训练无需启动 Blender。

运行时刻意沿用 V1 随项目附带的 **MuJoCo 4.0.0 优化引擎**，含原稀疏求解修复，与已安装在 Conda 环境中的官方 4.0.1 分开选择。版本和二进制校验见 `runtime/engine/manifest.json`。本轮没有改装 Conda，也没有切换到 GPU 物理求解。

## 验证与限制

2026-11-17 的自动检查覆盖共享控制、模型参数、呼吸、接触步长切换、严格 4 ms 控制边界、数值异常回滚、复位清空待执行指令、Gym 和采集数据，并新增双段回中及力分配回归。另执行真实工作台/Blender 联动检查。

双段大角度回中测试中，近端回到1°以内的仿真时间40→24ms，远端76→64ms；单段保持、斜向弯曲和接触后回位也已检查。保留原接触防摆动策略，接触惯量解除后再启用回位增强。这里的仿真时间不是用户实际等待时间，完整界面仍受计算负载影响。详见[双段回位响应记录](docs/return_response.md)。

当前采用自由运动 2 ms、回位 1 ms、正常接触 0.5 ms、困难接触 0.2 ms，CG 上限 500 次、容差 1e-10。控制目标每 4 ms 更新，几何路由与接触保护每个物理步更新。0.5/0.2 ms 切换时必要的 0.1 ms 对齐步以及异常时更细子步，确保控制周期不漂移。强接触仍可能慢于实时。

三条相同输入轨迹短测中，接触阶段计算速度约提高 1.8–2.1 倍，整条轨迹约提高 1.24–1.44 倍；最大已接受接触重叠分别为 0、0、0.283 mm。新旧几何导致接触位置及力不同，强制深部进给测试峰值力由约 8.63 N 增至 17.25 N，回中时仍受壁面约束，不能据此认定新旧物理等效。详细输入、时间、力和误差见 [接触优化记录](docs/contact_performance.md)。

此前接触优化批次（旧材质）的独立渲染短测中，正常导航内窥镜回传从14.14提高至29.52 FPS，完整GUI常规接触约19.3 FPS；详见 `data/validation/contact_gui.json`。当前粉色微纹理材质的固定视角对照约13.5–14.0 FPS，较同条件旧材质低3%–7%；完整GUI接触短测约14.3 FPS，回中后约0.061°/0.007°。不同批次负载不能混合计算加速比，**当前没有达到60 FPS**。详见 `data/validation/mucosa_gui.json` 及[内壁渲染记录](docs/mucosa_rendering.md)。

碰撞内面的双向采样最大误差约 0.268 mm，窄区域和高曲率区域分别约 0.171/0.190 mm；简化前后连通性和 74 个边界环保持。仍存在 6 对局部三角面交叉，且分类和误差检查为几何采样，尚未逐支解剖验证。不能把数值接触深度较小等同于完全不存在视觉穿透。

本版已可启动和操作，但**尚未完成全分支导航、长时间稳定性及实机联动验证**。原实机接口保留，未连接硬件测试，新的进程模式不开放未经验证的实机同步；需要时使用 `--classic`。保留原分割权重，未附带新训练的 PPO/VLA 策略。GPU 图像回读仍有开销，不能据此承诺整套仿真实时运行。测试证据位于 `data/validation/`。

## 目录

| 路径 | 作用 |
| --- | --- |
| `BronchTwin.exe`、`launch.py` | 统一启动 |
| `integration/controls.py` | 键盘与原罗盘共享控制 |
| `integration/workbench.py` | 原工作台接入 Blender、图像与状态匹配 |
| `integration/session.py`、`frame_channel.py` | Blender 生命周期、状态传输与共享图像 |
| `integration/gym_view.py` | 训练环境 RGB 接口 |
| `blender_live/blender_app.py`、`twin_view.py` | Blender 场景、材质、键盘和 GPU 图像输出 |
| `blender_live/scene_export.py` | 从当前模型导出显示数据，不推进物理 |
| `mujoco_desktop_system/window/`、`UI/` | 原工作台、标定、导航、训练界面 |
| `mujoco_desktop_system/window/camera_display.py` | 相机预览等比例显示及导航标记对齐 |
| `mujoco_desktop_system/runtime_v2/` | 原控制器的独立物理进程 |
| `mujoco_desktop_system/meshes/bronchtwin.xml` | 当前整合模型 |
| `mujoco_desktop_system/meshes/cable_robot_bronch_final_seg2.xml` | `--classic` 使用的 V1 回退模型 |
| `mujoco_desktop_system/agent_nav/` | PPO/VLA 环境、采集与训练 |
| `config/` | 保留的标定设置及来源记录 |
| `runtime/engine/` | 项目固定的优化引擎及许可证 |
| `data/` | 本项目的日志、场景缓存、录像、采集和验证结果 |
| `tests/` | 控制、物理兼容性、图像数据和接口验证 |
| `release_manifest.json` | 当前项目文件哈希清单，不包含运行数据 |

来源路径记录在 `config/integration_sources.json`，只作来源说明，运行不依赖来源目录。原 V1 的模型、材质、配准资源及权重中仍有实际引用的文件均保留。
