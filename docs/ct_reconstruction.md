# 肺部 CT 扫描三维仿真建模与中心线规划说明

本文档说明 BronchTwin 平台的肺部 CT 三维重建模块（`mujoco_desktop_system/window/ct_reconstruction.py`、`ct_dl_segmentation.py` 与 `ct_modeling_dialog.py`）的数据组织、统一全自动高保真重建管线及操作流程。

---

## 1. 数据集与预训练模型目录结构

所有肺部 CT 扫描体数据、预训练网络权重与生成的三维仿真模型包统一存放在项目 `data/` 目录（已被 `.gitignore` 忽略，不污染发布校验指纹）：

- **`data/pretrained_models/atm26/`（预训练三维深度学习气道模型权重）**
  - `T1_baseline/`：**双折集成（`fold_0`、`fold_1`）** ATM'26 连续性感知损失（Continuity-Aware Loss）3D 全分辨率 `nnU-Net v2` 支气管树分割模型（299 例多中心胸部 CT 训练，首次缺失时支持从 HuggingFace 自动拉取）
  - `T2_baseline/`：ATM'26 20 类解剖肺段支气管 + 主气管（`trachea` + `RB1..RB10` + `LB1+2..LB10`）3D `nnU-Net v2` 语义识别模型
- **`data/ct_scans/local/`（本地实验迁移 CT 数据）**
  - `2024-07-08_P146`：术中含连续体机器人金属显影薄层 `0.625 mm`（641 层 DICOM）与 `5.0 mm` 胸部 CT 序列
  - `2024-07-08_P148`：薄层 `0.625 mm`（640 层 DICOM）胸部 CT 序列
  - `2024-07-09_P148-SQ`：动物实验术前正压通气 `0.625 mm`（579 层 DICOM）胸部 CT
  - `2024-07-10_P147-SQ` / `2024-07-10_P147-SZ`：动物实验术前（503 层）与术中（556 层）`0.625 mm` 胸部 CT
  - `2026-07-28_ExVivo_Lung`：开放空气环境离体肺多组 `0.625 mm`（每组 480 层 DICOM，涵盖充气/塌陷状态及锐利肺核 `B_SHARP_C` / 软组织核 `B_SOFT_B`）扫描序列
- **`data/ct_scans/public/`（公开标准胸部/气道 CT 数据集）**
  - `AeroPath_Case01` – `AeroPath_Case05`：高分辨率临床胸部 CT（`*_CT_HR.nii.gz`）及参考标注掩膜
  - `Slicer_CTChest`：3D Slicer 厚层（`2.5 mm` 层厚）临床胸部 CT 体数据（`CTChest.nrrd`）
- **`data/ct_models/<model_id>/`（生成的仿真就绪 3D 模型包）**
  - `<model_id>.xml`：可直接被 MuJoCo 4.0 与原生 Blender 双视窗加载的完整物理仿真模型
  - `visual_airway.stl`：亚体素隐式距离场（SDF）高保真无接缝支气管内壁网格（支持 PyVista 解剖视窗、虚拟内窥镜与 Blender 湿润黏膜渲染）
  - `collision_wall.stl`：严格闭合双流形中空管壁碰撞网格（`BoundaryEdges = 0`、`NonManifoldEdges = 0`，兼容 MuJoCo `flexcomp` 非凸碰撞与 `LumenClearance` 管腔净空查询）
  - `centerline.igs`：标准 IGES Entity 106 Form 12 分段三维中心线拓扑树（无环连通树，兼容 `pathplan`、`SafeBranchPlanner`、`MujocoOutletMonitor` 与 `BronchialAnatomyClassifier`）
  - `ct_model_manifest.json` / `centerline_routes.json`：模型构建参数、主气管入口/隆突坐标、肺段语义编码（`branch_sem_codes`）与几何流形校验元数据

---

## 2. 单一全自动高保真 CT 重建与同轴配准管线（零人工调参）

平台采用**单一统一的端到端物理—深度学习混合隐式重建策略**，无需人工切换分割模式或调整 HU 阈值，即可自动适配临床薄/厚层 CT、造影/病变 CT、活体动物通气 CT、术中金属机器人伪影 CT 以及开放空气环境充气/塌陷离体肺 CT：

1. **标准医学 `LPS` 物理空间统一加载与伪影清洗（`SimpleITK`）**：
   - 原生支持多序列 DICOM 文件夹（GDCM 自动筛选主三维体序列，兼容压缩传输语法与任意扫描方位角）、NIfTI（`.nii` / `.nii.gz`）、NRRD（`.nrrd`）与 MetaImage（`.mhd` / `.mha`）。
   - 统一通过 `SimpleITK.DICOMOrient(..., "LPS")` 归一化至标准医学解剖轴向（`+Z` 头侧、`+Y` 背侧/`-Y` 腹侧、`+X` 患者左侧/`-X` 患者右侧），并自动清除圆形 CT 重建视野外的填充伪影（`0 HU` / `-3024 HU` 角区环）。
2. **GPU 三维各向异性保边恢复与通用纵隔条件化**：
   - **GPU 3D Perona-Malik 各向异性保边扩散**：针对锐利肺重建核（`B_SHARP_C`）或低剂量/金属条纹高噪扫描，在 GPU 上约 `0.15 s` 内消除空气与肺实质中的量子条纹噪声，同时无模糊完整保留 `1 mm` 薄壁细支气管边缘。
   - **离体肺标本自适应虚拟胸腔重构**：自动检测无胸壁开放空气标本，利用 `Z` 轴平移不变性（含倾斜容差与裸露气管 `D` 形环桥接保护）无损剥离塑料托盘与扫描床架，对塌陷/肺不张实质执行对比度归一化并合成 `+35 HU` 虚拟纵隔胸壁。
3. **3-Fold 集成 ATM'26 3D `nnU-Net` + 多尺度金字塔与亚体素黏膜水平集场**：
   - GPU 原生执行 **3 折集成 `Track 1`** 连续性支气管树概率推理、`1.38×` 细支气管多尺度金字塔增强与 **`Track 2`** 20 类解剖肺段/主气管语义推理。
   - 融合三折神经网络校准概率与亚体素 HU 半高黏膜过渡梯度，输出连续亚体素气道水平集场 `lumen_field_iso_zyx ∈ [0, 1]`。
4. **Huber IRLS 三维管腔质心拟合与零折角同轴初始位姿对准**：
   - **主气管入口与双侧主隆突精准定位**：融合 `Track 2` `trachea`（类别 `19`）语义约束、`T_wide` 中央粗干门户搜索与双侧主支气管子树平衡判据（兼容人类气管隆突与实验猪气管性支气管 `bronchus trachealis` 解剖结构），自动切除声门弯曲钩（`> 15.5°`）与过长颈段。
   - **Huber 鲁棒三维管腔质心同轴配准（$R \in SO(3), \det R = +1$）**：沿胸腔段直气管按 `2.2 mm` 轴向薄片提取真实三维管腔体素质心，经 Huber IRLS 鲁棒正交直线拟合消除离散骨架偏移，将真实气管管腔中心轴以 `< 0.5°` 精度严格对齐至平台 `model_mm` `+Y` 方向并锚定于机器人 Home 同轴入口 `[4.80, -95.00, 40.64] mm`。
5. **亚体素连续有符号距离场（SDF）+ $C^1$ Smooth-Min 无接缝双流形网格重建**：
   - 在 `model_mm` 空间构建亚体素欧氏有符号距离场 $\phi_{\text{CT}}$，通过 $C^1$ 多项式平滑最小值（`smin`）融合自适应末梢通航净空场，完整保留大气道真实软骨环与隆突形态，同时保证远端 5–7 级细支气管平滑锥度贯通、无体素阶梯伪影。
   - 提取该个体主气管原生二维连续距离场截面 $\phi_{\text{tr},2\text{D}}$ 并在距离场空间完成 $C^1$ 平滑过渡与管口圆角贯通，彻底消除传统二值体素外推产生的入口套袖台阶，直接提取 `bad_edges == 0` 的闭合双流形物理碰撞网格与高保真视觉网格。

---

## 3. 工作台操作流程

1. 启动平台（`python launch.py` 或双击 `BronchTwin.exe`）：
   - 可在启动页点击 **「CT 生成 3D 模型…」**，或在进入主工作台后点击顶部工具栏 **「◈ CT 三维建模」**。
2. 在弹窗左侧选择任意肺部 CT 数据（或点击「导入 DICOM 目录… / 导入 NIfTI/NRRD…」导入任意新 CT 扫描）。
3. 无需调整任何分割参数，直接点击 **「生成 3D 仿真模型」**，后台线程在 GPU 上全自动完成三维气道分割、肺段语义标注、主气管同轴配准与隐式 SDF 闭合流形网格打包。
4. 在模型库选中生成的模型并点击 **「加载到当前工作台与仿真」**，系统实时热切换左侧 3D 解剖视窗、虚拟内窥镜、肺段解剖识别器与 MuJoCo/Blender 仿真场景，随后即可直接选定末梢靶点执行路径规划与自动导航。
