<#
Builds the engine from the sources of this repository into engine\strata-nemochonk.exe (5 to 15 minutes the first time).

  powershell -ExecutionPolicy Bypass -File .\build.ps1

  -Cuda PATH      CUDA Toolkit 12.9 (default: the variable CUDA_PATH_V12_9, then CUDA_PATH)
  -Arch LIST      compute capability: 120a for RTX 50 cards, 89 for RTX 40, 86 for RTX 30 (default: the card of this PC). Several, for a
                  program that runs on all of them: -Arch '86;89;120a'
  -Target ncx     CMake targets, separated by commas; the test programs are listed in engine/src/nemochonk/CMakeLists.txt
  -Jobs N         compilers at the same time (default 4: each one takes 2 to 4 GB of RAM)
  -Clean          start again from nothing

Needs Visual Studio 2022 or its Build Tools ("Desktop development with C++", which brings CMake and Ninja) and the CUDA Toolkit 12.9.
#>
param(
    [string]$Cuda = '',
    [string]$Arch = '',
    [string[]]$Target = @('ncx'),
    [ValidateRange(1, 64)][int]$Jobs = 4,
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
function Stop-Build([string]$Text) { Write-Output "STOPPED: $Text"; exit 1 }

if (Get-OurProcess) { Stop-Build 'strata-c2-lite is running: run stop.ps1 first.' }
if (-not $Cuda) { $Cuda = if ($env:CUDA_PATH_V12_9) { $env:CUDA_PATH_V12_9 } else { $env:CUDA_PATH } }
if (-not $Cuda -or -not (Test-Path -LiteralPath (Join-Path $Cuda 'bin\nvcc.exe'))) { Stop-Build 'CUDA Toolkit 12.9 not found. Install it, or give its folder: -Cuda PATH' }
$Cuda = $Cuda.TrimEnd('\', '/')
$Target = @($Target | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if (-not $Arch) {
    $cap = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1)".Trim() }
    $Arch = switch ($cap) { '8.6' { '86' } '8.9' { '89' } default { '120a' } }
}
$Arch = ($Arch -split '[;, ]+' | Where-Object { $_ }) -join ';'

# --- The compiler: the variables of vcvars64.bat, in this process only
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = if (Test-Path -LiteralPath $vswhere) { & $vswhere -latest -products * -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1 }
if (-not $vs) { Stop-Build 'Visual Studio 2022 (or its Build Tools) with the C++ tools was not found.' }
foreach ($l in (& $env:ComSpec /d /s /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set")) {
    if ($l -match '^([^=]+)=(.*)$') { Set-Item -LiteralPath "Env:$($Matches[1])" -Value $Matches[2] }
}
$bundled = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$env:CUDA_PATH = $Cuda
$env:PATH = "$Cuda\bin;$env:PATH;$bundled\CMake\bin;$bundled\Ninja"
foreach ($t in 'cl', 'cmake', 'ninja') { if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Stop-Build "$t was not found (Visual Studio installer: `"Desktop development with C++`")." } }

# --- Build
$build = Join-Path $Here "build\$($Arch -replace ';', '-')"
$options = @(
    '-G', 'Ninja'
    '-S', ((Join-Path $Here '..\engine\src\nemochonk') -replace '\\', '/')
    '-B', ($build -replace '\\', '/')
    '-DCMAKE_BUILD_TYPE=Release'
    "-DCMAKE_CUDA_ARCHITECTURES=$Arch"
    "-DCMAKE_CUDA_COMPILER=$($Cuda -replace '\\', '/')/bin/nvcc.exe"
    "-DCUDAToolkit_ROOT=$($Cuda -replace '\\', '/')"
    '--log-level=WARNING'
)
if ($Clean) { $options += '--fresh' }
$ErrorActionPreference = 'Continue'          # compilers write warnings on stderr
& cmake @options
if ($LASTEXITCODE -ne 0) { Stop-Build "cmake failed (code $LASTEXITCODE)." }
& cmake --build $build -j $Jobs --target @Target
if ($LASTEXITCODE -ne 0) { Stop-Build "the build failed (code $LASTEXITCODE)." }
$ErrorActionPreference = 'Stop'

# --- The engine and the CUDA libraries, where start.ps1 looks for them; the test programs stay in the build folder, with the libraries too
New-Item -ItemType Directory -Force $EngineDir | Out-Null
foreach ($d in $CudaDlls) { foreach ($to in $EngineDir, $build) { if (-not (Test-Path -LiteralPath (Join-Path $to $d))) { Copy-Item -LiteralPath (Join-Path $Cuda "bin\$d") -Destination $to } } }
if ($Target -contains 'ncx') { Copy-Item -LiteralPath (Join-Path $build 'ncx.exe') -Destination $Engine -Force; [IO.File]::WriteAllText($ArchFile, "$Arch`n"); Write-Output "Engine: $Engine, SHA-256 $((Get-FileHash -LiteralPath $Engine -Algorithm SHA256).Hash.ToLower())" }
foreach ($t in $Target | Where-Object { $_ -ne 'ncx' }) { Write-Output "Built: $(Join-Path $build "$t.exe")" }
exit 0
