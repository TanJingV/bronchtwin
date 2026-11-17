param(
    [string]$Python = 'python',
    [string]$EnvironmentPath,
    [switch]$UseInstalledPackages,
    [switch]$RuntimeOnly
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $EnvironmentPath) { $EnvironmentPath = Join-Path $root '.venv-mujoco4' }
$EnvironmentPath = [System.IO.Path]::GetFullPath($EnvironmentPath)
& $Python -c "import os,struct,sys; assert os.name=='nt' and sys.version_info[:2]==(3,12) and struct.calcsize('P')==8, 'Windows x64 Python 3.12 is required'"
if ($LASTEXITCODE -ne 0) { throw 'Please select Windows x64 Python 3.12 with -Python.' }
$targetPython = Join-Path $EnvironmentPath 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $targetPython)) {
    $venvArgs = @('-m', 'venv')
    if ($UseInstalledPackages) { $venvArgs += '--system-site-packages' }
    $venvArgs += $EnvironmentPath
    & $Python @venvArgs
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the project environment.' }
}
& $targetPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize pip.' }
$requirements = if ($RuntimeOnly) { 'requirements-runtime.txt' } else { 'requirements.txt' }
& $targetPython -m pip install -r (Join-Path $root $requirements)
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. No successful installation is reported.' }
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
& $targetPython -B (Join-Path $root 'launch.py') --check
if ($LASTEXITCODE -ne 0) { throw 'The project runtime check failed. See the error above.' }
if (-not $RuntimeOnly) {
    & $targetPython -B -c "import stable_baselines3,open_clip,gymnasium; print('PPO/VLA dependencies available')"
    if ($LASTEXITCODE -ne 0) { throw 'PPO/VLA dependency import failed.' }
}
Write-Host ('Ready: ' + $targetPython)
Write-Host 'No hardware was connected. The default installation includes PPO/VLA code dependencies, not downloaded pretrained weights.'
