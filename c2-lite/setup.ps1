<#
Prepares strata-c2-lite on this PC. Everything stays in this folder: no administrator rights, nothing installed in Windows.

  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Model D:\models\Contour-C2-Lite-95B-A7B-MTP.gguf

  -Model PATH     the GGUF file; remembered in data\local.json, so it is needed once
  -Python PATH    the python.exe to use, 3.10 or newer, 64-bit (default: the one of the py launcher, then python)
  -CheckHash      also compare the SHA-256 of the model file with the published one (it reads all 27.4 GiB)

It looks at the PC, makes a Python environment (.venv, about 100 MB), takes three CUDA libraries from NVIDIA's packages on PyPI (557 MB to
download, only if they are not here yet) and writes the tokenizer folder from the GGUF. It can be run again: what is already there is kept.
#>
param(
    [string]$Model = '',
    [string]$Python = '',
    [switch]$CheckHash
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
$ModelName = 'Contour-C2-Lite-95B-A7B-MTP.gguf'
$ModelPage = 'https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF'
$ModelBytes = 29397340000
$ModelSha = 'b78eb872bc4002e8dbefcbc2ea44519dfe0117192266f721372f0139f30cc3eb'

function Stop-Setup([string]$Text) { Write-Output "STOPPED: $Text"; exit 1 }
function Invoke-Python([string]$What, [string[]]$Arguments) {
    & $VenvPython @Arguments
    if ($LASTEXITCODE -ne 0) { Stop-Setup "$What failed (code $LASTEXITCODE), see the lines above." }
}

if (Get-OurProcess) { Stop-Setup "strata-c2-lite is running. Stop it first: & `"$Here\stop.ps1`"" }
New-Item -ItemType Directory -Force $Data, $EngineDir | Out-Null

# --- The PC. Only a missing card stops the setup: the rest is said, and the person decides.
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Stop-Setup 'nvidia-smi was not found. An NVIDIA card and its driver are needed.' }
$cards = @(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits | Where-Object { $_ -match ',' } | ForEach-Object { , ($_ -split '\s*,\s*') })
if (-not $cards) { Stop-Setup 'nvidia-smi lists no card.' }
foreach ($c in $cards) { Write-Output "Card: $($c[0]), $($c[1]) MiB, compute capability $($c[2]), driver $($c[3])" }
$driver = $cards[0][3] -as [version]
if ($driver -and $driver -lt [version]'576.57') { Write-Output 'WARNING: a driver older than 576.57 was never tried. Update it: https://www.nvidia.com/drivers' }
if ($cards.Count -gt 1) { Write-Output 'NOTE: several cards. The engine takes the first one CUDA lists. To choose, type this before start.ps1, with the number of the line above, from 0:'; Write-Output '      $env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"; $env:CUDA_VISIBLE_DEVICES = "1"' }
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
Write-Output "RAM: $ram GiB"
if ($ram -lt 31) { Write-Output 'WARNING: made for 32 GB of RAM. With less, part of the model stays on the disk and everything is slow, or it does not start.' }
if (-not (Get-CimInstance Win32_PageFileUsage)) { Write-Output 'WARNING: Windows has no page file. It counts the memory of the card too, so 32 GB of RAM may not be enough without one.' }
$guard = try { "$((Get-MpComputerStatus -ErrorAction Stop).SmartAppControlState)" } catch { '' }
if ($guard -eq 'On') { Write-Output 'WARNING: Smart App Control is on. It blocks programs that are not signed, and this engine is not. See README.md, "When something goes wrong".' }

# --- The model file
if (-not $Model -and (Test-Path -LiteralPath $LocalFile)) { $Model = (Read-Json $LocalFile).model }
if (-not $Model) { Stop-Setup "Say where the model file is: .\setup.ps1 -Model D:\models\$ModelName`n         Download (29.4 GB): $ModelPage" }
if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) { Stop-Setup "No such file: $Model" }
$Model = (Resolve-Path -LiteralPath $Model).ProviderPath
$letters = [Text.Encoding]::Default          # the letters of the language of Windows: the engine opens its files with these only
foreach ($p in $Here, $Model) { if ($letters.GetString($letters.GetBytes($p)) -ne $p) { Stop-Setup "the engine cannot open a path with these letters: $p`n         Move it to a folder with a plain name." } }
$bytes = (Get-Item -LiteralPath $Model).Length
if ($bytes -ne $ModelBytes) {
    if ((Split-Path $Model -Leaf) -eq $ModelName) { Stop-Setup "$Model has $bytes bytes, $ModelBytes expected. The download is not complete, or the author published a new version (see `"Another file`" in README.md)." }
    Write-Output "WARNING: this is not $ModelName. The engine was only checked with that file."
}
Write-Output "Model: $Model"
if ($CheckHash) {
    Write-Output 'SHA-256 of the model file (a minute or more)...'
    if ((Get-FileHash -LiteralPath $Model -Algorithm SHA256).Hash -ne $ModelSha) { Stop-Setup 'The SHA-256 is not the published one. Download the file again.' }
    Write-Output 'SHA-256: as published'
}

# --- The engine
if (-not (Test-Path -LiteralPath $Engine)) { Stop-Setup "No engine in $EngineDir.`n         Take the ready-made zip from the Releases page of this repository, or build it: .\build.ps1 (see README.md)." }
$arch = if (Test-Path -LiteralPath $ArchFile) { "$(Get-Content -LiteralPath $ArchFile -TotalCount 1)".Trim() } else { '120a' }
$needs = $arch -split '[^0-9a-z]+' | ForEach-Object { ($_ -replace '^(\d+)(\d)[a-z]?$', '$1.$2') -as [version] } | Where-Object { $_ } | Sort-Object | Select-Object -First 1
if ($needs -and -not ($cards | Where-Object { $has = $_[2] -as [version]; -not $has -or $has -ge $needs })) { Stop-Setup "this engine needs a card of compute capability $needs or more (8.6 is RTX 30, 8.9 RTX 40, 12.0 RTX 50). See `"Another card`" in README.md." }

# --- Python
if (-not (Test-Path -LiteralPath $VenvPython)) {
    $code = "import sys,struct;print('%d.%d %d %s'%(sys.version_info[0],sys.version_info[1],struct.calcsize('P')*8,sys.executable))"
    $found = $null
    foreach ($t in $(if ($Python) { $Python } else { 'py', 'python', 'python3' })) {
        if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { continue }
        $pre = @(if ($t -eq 'py') { '-3' })
        try { $o = & $t @pre -I -c $code 2>$null | Select-Object -First 1 } catch { continue }          # the Microsoft Store placeholder ends here
        if ("$o" -match '^3\.(\d+) 64 (.+)$' -and [int]$Matches[1] -ge 10) { $found = $Matches[2].Trim(); break }
    }
    if (-not $found) { Stop-Setup "$(if ($Python) { "$Python is not a 64-bit Python 3.10 or newer." } else { 'Python 3.10 or newer (64-bit) is needed.' }) One way: winget install Python.Python.3.13, then open a new terminal." }
    Write-Output "Python: $found, environment in $Here\.venv"
    & $found -I -m venv (Join-Path $Here '.venv')
    if ($LASTEXITCODE -ne 0) { Stop-Setup "python -m venv failed (code $LASTEXITCODE)." }
}
$requirements = Join-Path $Here '..\terminal\requirements.txt'
Invoke-Python 'pip install' @('-I', '-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-r', $requirements)

# --- The CUDA libraries, next to the engine
if ($CudaDlls | Where-Object { -not (Test-Path -LiteralPath (Join-Path $EngineDir $_)) }) {
    Write-Output 'CUDA 12.9 libraries from PyPI (557 MB)...'
    $wheels = Join-Path $Data 'wheels'
    Invoke-Python 'pip download' @('-I', '-m', 'pip', 'download', '--disable-pip-version-check', '-q', '--no-deps', '--require-hashes', '--only-binary', ':all:', '-d', $wheels, '-r', (Join-Path $Here 'requirements-cuda.txt'))
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    foreach ($w in Get-ChildItem -LiteralPath $wheels -Filter *.whl) {
        $zip = [IO.Compression.ZipFile]::OpenRead($w.FullName)
        try { foreach ($e in $zip.Entries) { if ($CudaDlls -contains $e.Name) { [IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $EngineDir $e.Name), $true) } } }
        finally { $zip.Dispose() }
    }
    Remove-Item -LiteralPath $wheels -Recurse -Force -Confirm:$false
    foreach ($d in $CudaDlls) { if (-not (Test-Path -LiteralPath (Join-Path $EngineDir $d))) { Stop-Setup "$d was not in NVIDIA's packages." } }
}

# --- The tokenizer, from the GGUF
Write-Output 'Tokenizer from the GGUF...'
Invoke-Python 'The tokenizer' @('-X', 'utf8', '-I', '-B', (Join-Path $Here 'tokenizer_from_gguf.py'), $Model, $Tokenizer)
Write-Json $LocalFile @{ model = $Model }

Write-Output ''
Write-Output 'Ready. Close the browser and the games (the model takes almost all of 32 GB), then:'
Write-Output "  start: powershell -ExecutionPolicy Bypass -File `"$Here\start.ps1`""
Write-Output "  stop:  powershell -ExecutionPolicy Bypass -File `"$Here\stop.ps1`""
exit 0
