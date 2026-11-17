param([string]$OutputPath)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (-not $OutputPath) { $OutputPath = Join-Path $projectRoot 'BronchTwin.exe' }
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
if (-not (Test-Path -LiteralPath $compiler)) {
    throw 'The Windows .NET Framework C# compiler is unavailable.'
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'app.ico'))) {
    throw 'The application icon app.ico is missing.'
}
$compilerArguments = @(
    '/nologo', '/target:winexe', '/platform:anycpu', '/optimize+', '/codepage:65001',
    '/r:System.dll', '/r:System.Core.dll', '/r:System.Drawing.dll',
    '/r:System.Windows.Forms.dll', '/r:System.Web.Extensions.dll',
    ('/win32icon:' + (Join-Path $PSScriptRoot 'app.ico')),
    ('/win32manifest:' + (Join-Path $PSScriptRoot 'launcher.manifest')),
    ('/out:' + $OutputPath), (Join-Path $PSScriptRoot 'Launcher.cs')
)
& $compiler @compilerArguments
if ($LASTEXITCODE -ne 0) { throw 'Desktop launcher compilation failed.' }
Get-FileHash -LiteralPath $OutputPath -Algorithm SHA256
