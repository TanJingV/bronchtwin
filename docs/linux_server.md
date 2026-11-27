# Linux 服务器部署与运行说明

在 Linux x86_64 服务器环境（Python 3.12）下，进入项目根目录运行以下命令即可完成运行环境与引擎校验：

```bash
cd ~/bronchtwin
.venv/bin/python -B launch.py --check
```

## 打开工作台与 Blender 孪生视窗

在具备图形桌面的会话中，可直接运行 `.venv/bin/python launch.py` 打开启动模式选择窗口。在配置了 VirtualGL 与 NVIDIA EGL 的远程桌面会话中，可指定独立显卡执行双窗口硬件加速渲染（需当前终端已有可用 `DISPLAY`）：

```bash
cd ~/bronchtwin
export __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/.server/nvidia-egl.json"
export LD_LIBRARY_PATH="$PWD/.server/virtualgl/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export BLENDER_EXE="$PWD/.server/blender-opengl"
export VGL_COMPRESS=proxy
.server/virtualgl/opt/VirtualGL/bin/vglrun -d egl1 .venv/bin/python launch.py
```

## 引擎与核心文件位置

| 位置 | 用途 |
| --- | --- |
| `.venv/bin/python` | 项目专用 Python 3.12 运行环境 |
| `runtime/blender-linux/blender` | Blender 5.2.2 LTS（Linux 可选部署路径） |
| `runtime/opencv-linux-gui/` | `--classic` 回退模式的 OpenCV 独立罗盘窗口依赖 |
| `runtime/engine/linux-x86_64/manifest.json` | Linux 原生定制引擎版本与二进制指纹清单 |
| `runtime/engine/source/` | Windows 与 Linux 共用的 MuJoCo 4.0.0 上游补丁与许可证 |
| `mujoco_desktop_system/meshes/bronchtwin.xml` | 跨平台共用的双段连续体支气管机器人整机模型 |

如需基于本地编译好的 MuJoCo 4.0.0 CMake 构建目录重新打包 Linux 引擎绑定，可运行：

```bash
.venv/bin/python -B tools/install_linux_engine.py <cmake_build_dir>
```

该脚本自动核验补丁源文件哈希、引擎版本号及四个扩展缓存接口，并输出 `runtime/engine/linux-x86_64/`。
