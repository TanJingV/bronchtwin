// Windows GUI entry. Select the requested workbench through the shared Python
// bootstrap, using the verified engine and unchanged controller settings.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;

[assembly: AssemblyTitle("BronchTwin")]
[assembly: AssemblyDescription("V1 workbench and Blender simulation")]
[assembly: AssemblyProduct("BronchTwin")]
[assembly: AssemblyVersion("2.1.0.0")]
[assembly: AssemblyFileVersion("2.1.0.0")]

namespace BronchoscopeDesktop {
    internal sealed class Options {
        public bool Check, Console;
        public string RenderProfile, Python;
        public static Options Parse(string[] args) {
            var result = new Options();
            for (int i = 0; i < args.Length; i++) {
                if (args[i] == "--check") result.Check = true;
                else if (args[i] == "--console") result.Console = true;
                else if (args[i] == "--python" && i+1 < args.Length) result.Python = args[++i];
                else if (args[i] == "--render-profile" && i+1 < args.Length) {
                    result.RenderProfile = args[++i];
                    if (result.RenderProfile != "original" && result.RenderProfile != "enhanced" && result.RenderProfile != "filament")
                        throw new ArgumentException("无效的显示设置：" + result.RenderProfile);
                } else throw new ArgumentException("无法识别启动参数：" + args[i]);
            }
            return result;
        }
    }

    internal sealed class SessionLog : IDisposable {
        private readonly object gate = new object();
        private StreamWriter writer;
        public readonly string PathName;
        public SessionLog(string root) {
            string folder = Path.Combine(root, "data", "logs", "desktop_launcher");
            Directory.CreateDirectory(folder);
            PathName = Path.Combine(folder, "launch_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff") + "_" + Process.GetCurrentProcess().Id + ".log");
            writer = new StreamWriter(PathName, false, new UTF8Encoding(false));
            writer.AutoFlush = true;
        }
        public void Write(string message) {
            lock (gate) {
                if (writer != null && message != null)
                    writer.WriteLine(DateTime.Now.ToString("HH:mm:ss.fff") + " " + message);
            }
        }
        public void Dispose() {
            lock (gate) { if (writer != null) { writer.Dispose(); writer = null; } }
        }
    }

    internal sealed class LaunchPlan {
        public string Root, Python, BasePython, Model, EnginePython, Binary, BinaryHash;
        public readonly string RuntimeToken = Guid.NewGuid().ToString("N");
        public static readonly JavaScriptSerializer Json = new JavaScriptSerializer();
        public static Dictionary<string, object> ReadJson(string path) {
            if (!File.Exists(path)) throw new FileNotFoundException("缺少启动所需文件：\n" + path);
            return Json.Deserialize<Dictionary<string, object>>(File.ReadAllText(path, Encoding.UTF8));
        }
        public static string Field(Dictionary<string, object> data, string name) {
            object value;
            if (!data.TryGetValue(name, out value) || !(value is string) || String.IsNullOrWhiteSpace((string)value))
                throw new InvalidDataException("启动配置缺少有效字段：" + name);
            return (string)value;
        }
        public static string Digest(string path) {
            using (var stream = File.OpenRead(path))
            using (var hash = SHA256.Create())
                return BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }
        private static void Verify(string path, string expected, string label) {
            if (!File.Exists(path)) throw new FileNotFoundException("找不到" + label + "：\n" + path);
            if (!String.Equals(Digest(path), expected, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException(label + "与已验证版本不一致，请检查项目配置。\n" + path);
        }
        private static bool IsCompatiblePython(string path) {
            if (!File.Exists(path)) return false;
            try {
                var info = new ProcessStartInfo(path,
                    "-I -S -c \"import os,struct,sys; sys.exit(0 if os.name=='nt' and sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 else 1)\"");
                info.UseShellExecute = false;
                info.CreateNoWindow = true;
                info.WindowStyle = ProcessWindowStyle.Hidden;
                info.RedirectStandardOutput = true;
                info.RedirectStandardError = true;
                using (var process = Process.Start(info)) {
                    if (!process.WaitForExit(5000)) { process.Kill(); return false; }
                    return process.ExitCode == 0;
                }
            } catch { return false; }
        }
        private static bool IsBronchoscopeEnvironment(string folder) {
            return !String.IsNullOrWhiteSpace(folder) && String.Equals(
                Path.GetFileName(folder.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)),
                "Bronchoscope", StringComparison.OrdinalIgnoreCase);
        }
        private static string FindPython(string root, string requested) {
            requested = requested ?? Environment.GetEnvironmentVariable("BRONCHOSCOPE_PYTHON");
            if (!String.IsNullOrWhiteSpace(requested)) {
                if (!File.Exists(requested)) throw new FileNotFoundException("指定的 Python 不存在：\n" + requested);
                if (!IsCompatiblePython(requested))
                    throw new InvalidOperationException("指定的环境不是可用的 Windows 64 位 Python 3.12：\n" + requested);
                return Path.GetFullPath(requested);
            }
            var candidates = new List<string> { Path.Combine(root, ".venv-mujoco4", "Scripts", "python.exe") };
            string conda = Environment.GetEnvironmentVariable("CONDA_PREFIX");
            if (IsBronchoscopeEnvironment(conda)) candidates.Add(Path.Combine(conda, "python.exe"));
            string environments = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".conda", "environments.txt");
            if (File.Exists(environments)) {
                foreach (string line in File.ReadAllLines(environments)) {
                    string folder = line.Trim();
                    if (IsBronchoscopeEnvironment(folder))
                        candidates.Add(Path.Combine(folder, "python.exe"));
                }
            }
            if (!String.IsNullOrWhiteSpace(conda)) candidates.Add(Path.Combine(conda, "python.exe"));
            foreach (string directory in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator)) {
                if (directory.IndexOf("WindowsApps", StringComparison.OrdinalIgnoreCase) < 0 && !String.IsNullOrWhiteSpace(directory))
                    candidates.Add(Path.Combine(directory.Trim('"'), "python.exe"));
            }
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string candidate in candidates)
                if (seen.Add(candidate) && IsCompatiblePython(candidate)) return Path.GetFullPath(candidate);
            throw new FileNotFoundException("未找到 Python 运行环境。请先安装 Windows 64 位 Python 3.12，然后运行 setup.ps1。也可用 --python 指定已有环境。保存或移动项目不需要修改源码中的路径。");
        }
        public static LaunchPlan Load(string root, Options options) {
            var plan = new LaunchPlan();
            plan.Root = root;
            var profile = ReadJson(Path.Combine(root, "mujoco_desktop_system", "modeling_v2", "legacy_model_profile.json"));
            plan.Python = FindPython(root, options.Python);
            string directory = Path.GetDirectoryName(plan.Python);
            string prefix = String.Equals(Path.GetFileName(directory), "Scripts", StringComparison.OrdinalIgnoreCase)
                ? Path.GetDirectoryName(directory) : directory;
            plan.BasePython = prefix;
            string configuration = Path.Combine(prefix, "pyvenv.cfg");
            if (File.Exists(configuration)) {
                foreach (string line in File.ReadAllLines(configuration)) {
                    int separator = line.IndexOf('=');
                    if (separator >= 0 && line.Substring(0, separator).Trim() == "home")
                        plan.BasePython = line.Substring(separator+1).Trim();
                }
                if (!String.IsNullOrEmpty(plan.BasePython) && !File.Exists(Path.Combine(plan.BasePython, "python.exe")))
                    throw new FileNotFoundException("项目所需的 Python 运行环境已移动或不可用：\n" + plan.BasePython);
            }
            string modelKey = "model";
            plan.Model = Path.GetFullPath(Path.Combine(root, Field(profile, modelKey)));
            Verify(plan.Model, Field(profile, modelKey+"_sha256"), "仿真模型");
            string manifestPath = Path.GetFullPath(Path.Combine(root, Field(profile, "engine_manifest")));
            var manifest = ReadJson(manifestPath);
            plan.EnginePython = Path.Combine(Path.GetDirectoryName(manifestPath), "python");
            plan.Binary = Path.Combine(plan.EnginePython, "mujoco", "mujoco.dll");
            plan.BinaryHash = Field(manifest, "binary_sha256");
            Verify(plan.Binary, plan.BinaryHash, "物理引擎");
            return plan;
        }
        public ProcessStartInfo StartInfo(Options options) {
            var info = new ProcessStartInfo(Python,
                "-m mujoco_desktop_system.desktop_launcher" +
                (options.Console ? " --console" : "") + (options.Check ? " --check" : ""));
            info.WorkingDirectory = Root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.WindowStyle = ProcessWindowStyle.Hidden;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            info.StandardOutputEncoding = Encoding.UTF8;
            info.StandardErrorEncoding = Encoding.UTF8;
            info.EnvironmentVariables["PYTHONPATH"] = EnginePython + Path.PathSeparator + Root;
            info.EnvironmentVariables.Remove("PYTHONHOME");
            info.EnvironmentVariables["PYTHONUTF8"] = "1";
            info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            info.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            info.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            info.EnvironmentVariables["BRONCHOSCOPE_DESKTOP_SESSION"] = RuntimeToken;
            info.EnvironmentVariables["BRONCHOSCOPE_MUJOCO_MODEL_XML"] = Model;
            info.EnvironmentVariables["BRONCHOSCOPE_PROCESS_PHYSICS"] = "1";
            info.EnvironmentVariables["BRONCHTWIN"] = "1";
            if (options.RenderProfile != null) info.EnvironmentVariables["BRONCHOSCOPE_RENDER_PROFILE"] = options.RenderProfile;
            // Explorer does not inherit an activated Conda shell. Add only the
            // selected runtime's DLL folders to this child process, not Windows.
            var paths = new List<string> { Path.Combine(EnginePython, "mujoco"), Path.GetDirectoryName(Python) };
            if (!String.IsNullOrEmpty(BasePython)) {
                paths.Add(BasePython);
                paths.Add(Path.Combine(BasePython, "Library", "bin"));
                paths.Add(Path.Combine(BasePython, "DLLs"));
            }
            info.EnvironmentVariables["PATH"] = String.Join(Path.PathSeparator.ToString(), paths) + Path.PathSeparator + info.EnvironmentVariables["PATH"];
            return info;
        }
        public Dictionary<string, object> Describe(Options options) {
            return new Dictionary<string, object> {
                { "project_root", Root }, { "python", Python }, { "model", Model },
                { "engine_python", EnginePython }, { "binary_sha256", BinaryHash },
                { "application_entry", "mujoco_desktop_system" },
                { "console", options.Console }, { "process_physics", "1" }
            };
        }
    }

    internal sealed class Splash : Form {
        public readonly Label Status;
        public Splash(bool console) {
            Text = Program.Title;
            Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location);
            ClientSize = new Size(460, 190);
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            MinimizeBox = false;
            ControlBox = false;
            ShowInTaskbar = false;
            BackColor = Color.FromArgb(23, 36, 53);
            ForeColor = Color.FromArgb(238, 245, 250);
            Font = new Font("Microsoft YaHei UI", 10F);
            AutoScaleMode = AutoScaleMode.Dpi;
            var logo = new PictureBox { Location = new Point(26, 31), Size = new Size(56, 56),
                Image = new Icon(Icon, 56, 56).ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom };
            Controls.Add(logo);
            Controls.Add(new Label { Text = Program.Title, AutoSize = true,
                Location = new Point(99, 31), Font = new Font("Microsoft YaHei UI", 16F, FontStyle.Bold) });
            Controls.Add(new Label { Text = "Blender · 原生控制区 / 原工作台", AutoSize = true,
                Location = new Point(102, 69), ForeColor = Color.FromArgb(165, 186, 204) });
            Status = new Label { Text = "正在检查运行环境…", AutoSize = false,
                Location = new Point(28, 114), Size = new Size(404, 30), ForeColor = Color.FromArgb(199, 218, 231) };
            Controls.Add(Status);
            Controls.Add(new ProgressBar { Location = new Point(28, 154), Size = new Size(404, 5),
                Style = ProgressBarStyle.Marquee, MarqueeAnimationSpeed = 25 });
        }
    }

    internal sealed class WorkbenchContext : ApplicationContext {
        private readonly string root;
        private readonly Options options;
        private readonly SessionLog log;
        private readonly Splash splash;
        private readonly System.Windows.Forms.Timer timer;
        private Process child;
        private Process runtime;
        private int runtimePid;
        private readonly Stopwatch elapsed = new Stopwatch();
        private bool visible, finishing;
        public WorkbenchContext(string root, Options options, SessionLog log) {
            this.root = root; this.options = options; this.log = log;
            splash = new Splash(options.Console);
            timer = new System.Windows.Forms.Timer { Interval = 150 };
            timer.Tick += Tick;
            splash.Shown += delegate { splash.BeginInvoke(new Action(Start)); };
            splash.Show();
        }
        private void Start() {
            try {
                var plan = LaunchPlan.Load(root, options);
                log.Write(LaunchPlan.Json.Serialize(plan.Describe(options)));
                splash.Status.Text = "正在打开工作台，请稍候…";
                child = Program.StartChild(plan, options, log,
                    delegate(int pid) { Interlocked.Exchange(ref runtimePid, pid); });
                Program.WriteState(root, child);
                elapsed.Start();
                timer.Start();
            } catch (Exception error) { Finish(1, error.Message); }
        }
        private void Tick(object sender, EventArgs args) {
            try {
                if (child.HasExited) {
                    child.WaitForExit();  // Drain redirected output before closing the log.
                    Finish(child.ExitCode, null);
                    return;
                }
                if (runtime == null) {
                    int pid = Interlocked.CompareExchange(ref runtimePid, 0, 0);
                    if (pid > 0) {
                        try {
                            runtime = Process.GetProcessById(pid);
                            Program.WriteState(root, runtime);
                        } catch (ArgumentException) { /* Child may have already closed normally. */ }
                    }
                }
                if (!visible) {
                    Process gui = runtime ?? child;
                    gui.Refresh();
                    IntPtr window = gui.HasExited ? IntPtr.Zero : gui.MainWindowHandle;
                    if (window != IntPtr.Zero && Program.IsWindowVisible(window)) {
                        visible = true;
                        log.Write("Workbench window ready after " + elapsed.Elapsed.TotalSeconds.ToString("F2") + " s");
                        splash.Hide();
                    } else if (elapsed.Elapsed.TotalSeconds > 15) {
                        splash.Status.Text = "正在加载界面组件（" + (int)elapsed.Elapsed.TotalSeconds + " 秒）…";
                    }
                }
            } catch (Exception error) { Finish(1, error.Message); }
        }
        private void Finish(int code, string error) {
            if (finishing) return;
            finishing = true;
            timer.Stop();
            splash.Hide();
            Program.Result = code;
            log.Write("Process exit: " + code + (error == null ? "" : " / " + error));
            if (code != 0) {
                string message = error ?? "工作台意外退出，请查看本次日志。";
                MessageBox.Show(message + "\n\n日志位置：\n" + log.PathName,
                    Program.Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            Program.ClearState(root);
            if (child != null) child.Dispose();
            if (runtime != null) runtime.Dispose();
            timer.Dispose();
            splash.Dispose();
            ExitThread();
        }
    }

    internal static class Program {
        public const string Title = "支气管机器人仿真平台";
        public static int Result;
        [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr handle);
        [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr handle);
        [DllImport("user32.dll")] private static extern bool ShowWindowAsync(IntPtr handle, int command);
        [DllImport("user32.dll")] private static extern bool IsIconic(IntPtr handle);
        private static string StatePath(string root) { return Path.Combine(root, "data", "logs", "desktop_launcher", "running.json"); }
        public static Process StartChild(LaunchPlan plan, Options options, SessionLog log, Action<int> onRuntimePid = null) {
            var process = new Process { StartInfo = plan.StartInfo(options) };
            log.Write("Python entry: " + process.StartInfo.Arguments);
            string prefix = "BRONCHOSCOPE_DESKTOP_PID:" + plan.RuntimeToken + ":";
            process.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) {
                if (e.Data == null) return;
                log.Write("[out] " + e.Data);
                int pid;
                if (onRuntimePid != null && e.Data.StartsWith(prefix, StringComparison.Ordinal) &&
                    Int32.TryParse(e.Data.Substring(prefix.Length), out pid) && pid > 0)
                    onRuntimePid(pid);
            };
            process.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (e.Data != null) log.Write("[err] " + e.Data); };
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            return process;
        }
        public static void WriteState(string root, Process child) {
            var current = Process.GetCurrentProcess();
            var state = new Dictionary<string, object> {
                { "launcher_pid", current.Id }, { "launcher_start", current.StartTime.ToUniversalTime().Ticks },
                { "child_pid", child.Id }, { "child_start", child.StartTime.ToUniversalTime().Ticks }
            };
            File.WriteAllText(StatePath(root), LaunchPlan.Json.Serialize(state), new UTF8Encoding(false));
        }
        public static void ClearState(string root) {
            try {
                string path = StatePath(root);
                if (File.Exists(path) && Convert.ToInt32(LaunchPlan.ReadJson(path)["launcher_pid"]) == Process.GetCurrentProcess().Id)
                    File.Delete(path);
            } catch { /* A stale diagnostic file must never prevent exit. */ }
        }
        private static void ActivateExisting(string root) {
            try {
                var state = LaunchPlan.ReadJson(StatePath(root));
                foreach (string key in new[] { "child", "launcher" }) {
                    using (var p = Process.GetProcessById(Convert.ToInt32(state[key+"_pid"]))) {
                        if (p.StartTime.ToUniversalTime().Ticks != Convert.ToInt64(state[key+"_start"])) continue;
                        IntPtr window = p.MainWindowHandle;
                        if (window != IntPtr.Zero && IsWindowVisible(window)) {
                            if (IsIconic(window)) ShowWindowAsync(window, 9);
                            SetForegroundWindow(window);
                            return;
                        }
                    }
                }
            } catch { }
            MessageBox.Show("工作台正在启动或已经运行，请切换到已有窗口。", Title,
                MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        private static string MutexName(string root) {
            using (var sha = SHA256.Create()) {
                string id = BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(root.ToUpperInvariant()))).Replace("-", "").Substring(0, 24);
                return "Local\\BronchoscopeDesktop_" + id;
            }
        }
        [STAThread]
        public static int Main(string[] args) {
            string root = Path.GetFullPath(AppDomain.CurrentDomain.BaseDirectory).TrimEnd(Path.DirectorySeparatorChar);
            bool checkRequested = Array.IndexOf(args, "--check") >= 0;
            SessionLog log = null;
            try {
                var options = Options.Parse(args);
                if (options.Check) {
                    log = new SessionLog(root);
                    var report = new Dictionary<string, object>();
                    try {
                        var plan = LaunchPlan.Load(root, options);
                        report = plan.Describe(options);
                        using (var process = StartChild(plan, options, log)) {
                            process.WaitForExit();
                            Result = process.ExitCode;
                        }
                        report["ok"] = Result == 0;
                        report["exit_code"] = Result;
                    } catch (Exception error) {
                        Result = 1; report["ok"] = false; report["error"] = error.Message;
                        log.Write(error.ToString());
                    }
                    report["log"] = log.PathName;
                    File.WriteAllText(Path.Combine(root, "data", "logs", "desktop_launcher", "last-check.json"),
                        LaunchPlan.Json.Serialize(report), new UTF8Encoding(false));
                    return Result;
                }
                using (var mutex = new Mutex(false, MutexName(root))) {
                    bool owned;
                    try { owned = mutex.WaitOne(0, false); } catch (AbandonedMutexException) { owned = true; }
                    if (!owned) { ActivateExisting(root); return 0; }
                    try {
                        log = new SessionLog(root);
                        Application.EnableVisualStyles();
                        Application.SetCompatibleTextRenderingDefault(false);
                        Application.Run(new WorkbenchContext(root, options, log));
                        return Result;
                    } finally { mutex.ReleaseMutex(); }
                }
            } catch (Exception error) {
                if (log != null) log.Write(error.ToString());
                if (!checkRequested) MessageBox.Show(error.Message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            } finally { if (log != null) log.Dispose(); }
        }
    }
}
