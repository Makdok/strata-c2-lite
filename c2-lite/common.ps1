# Shared by setup.ps1, start.ps1, stop.ps1 and build.ps1: where things are, and what runs. Nothing here changes anything.
$Here = $PSScriptRoot
$Data = Join-Path $Here 'data'
$EngineDir = Join-Path $Here 'engine'
$Engine = Join-Path $EngineDir 'strata-nemochonk.exe'
$ArchFile = Join-Path $EngineDir 'arch.txt'          # the cards the engine was built for: 86 is compute capability 8.6, RTX 30; 89 RTX 40; 120a RTX 50
$VenvPython = Join-Path $Here '.venv\Scripts\python.exe'
$LocalFile = Join-Path $Data 'local.json'          # what setup.ps1 found on this PC: the path of the model file
$RunFile = Join-Path $Data 'run.json'              # the server config of the last start
$StateFile = Join-Path $Data 'state.json'
$Tokenizer = Join-Path $Data 'tokenizer'
$CudaDlls = 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'

# MiB in use on the card (the first one, or the one that CUDA_VISIBLE_DEVICES names by its number), -1 when nvidia-smi does not answer
function Get-CardMiB {
    $ErrorActionPreference = 'Continue'          # Windows PowerShell turns a line on stderr into an exception otherwise
    $card = if ($env:CUDA_VISIBLE_DEVICES -match '^\d+$') { $env:CUDA_VISIBLE_DEVICES } else { '0' }
    $n = nvidia-smi -i $card --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($n -match '^\s*\d+') { [int]$n } else { -1 }
}

# true once the server on this port has loaded the model
function Test-Loaded([int]$Port) {
    $ErrorActionPreference = 'Continue'
    "$(curl.exe -s -m 2 "http://127.0.0.1:$Port/health" 2>$null)" -match '"loaded":\s*true'
}

function Get-FreeRamGiB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }

# The processes of this folder, and only them: the server (it runs with data\run.json) and the engine (it is engine\strata-nemochonk.exe)
function Get-OurProcess {
    @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($RunFile) } | ForEach-Object { [int]$_.ProcessId }) +
    @(Get-Process strata-nemochonk -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Engine } | ForEach-Object { $_.Id })
}

function Read-Json([string]$Path) { Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
function Write-Json([string]$Path, $Value) { [IO.File]::WriteAllText($Path, ($Value | ConvertTo-Json -Depth 8), (New-Object Text.UTF8Encoding $false)) }
