# Shared by setup.ps1, start.ps1, stop.ps1, test.ps1 and build.ps1: where things are, and what runs. Nothing here changes anything.
$Here = $PSScriptRoot
$Data = Join-Path $Here 'data'
$EngineDir = Join-Path $Here 'engine'
$Engine = Join-Path $EngineDir 'antchonk.exe'
$ArchFile = Join-Path $EngineDir 'arch.txt'          # the cards the engine was built for: 86 is compute capability 8.6, RTX 30; 89 RTX 40; 120a RTX 50
$VenvPython = Join-Path $Here '.venv\Scripts\python.exe'
$LocalFile = Join-Path $Data 'local.json'          # what setup.ps1 found on this PC: the model file, the drafter, the picture reader
$RunFile = Join-Path $Data 'run.json'              # the server config of the last start
$StateFile = Join-Path $Data 'state.json'
$Tokenizer = Join-Path $Data 'tokenizer'
$ServerLog = Join-Path $Data 'server.log'
$EngineLog = Join-Path $Data 'engine.log'
$CudaDlls = 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll'
$TrunkGiB = 4.5          # of the card: the part of the model that is always there, a context of some 40,000 tokens, and 1 GiB left to Windows

# The cards, in the order of nvidia-smi: name, memory in GiB, compute capability, driver. $null without nvidia-smi
function Get-Cards {
    $ErrorActionPreference = 'Continue'          # Windows PowerShell turns a line on stderr into an exception otherwise
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $null }
    @(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits 2>$null | Where-Object { $_ -match ',' } | ForEach-Object {
            $c = $_ -split '\s*,\s*'
            [pscustomobject]@{ name = $c[0]; gib = [math]::Round([double]$c[1] / 1024, 1); cap = $c[2] -as [version]; driver = $c[3] }
        })
}
# The number of the card the engine will take: the first one, or the one that CUDA_VISIBLE_DEVICES names
function Get-CardNumber { if ($env:CUDA_VISIBLE_DEVICES -match '^\d+$') { [int]$env:CUDA_VISIBLE_DEVICES } else { 0 } }

# MiB in use on that card, -1 when nvidia-smi does not answer
function Get-CardMiB {
    $ErrorActionPreference = 'Continue'
    $n = nvidia-smi -i (Get-CardNumber) --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($n -match '^\s*\d+') { [int]$n } else { -1 }
}

# How pictures are read (config.json, "pictures"). auto is demand: the card takes the picture reader from its file for each picture, and gives the room back. gpu: the reader stays on the card. cpu: the processor, slow
function Get-PicturePlace([string]$Setting) { if ($Setting -in 'cpu', 'gpu') { $Setting } else { 'demand' } }

# Does the drafter run (config.json, "drafter": on, off or auto)? It takes 1 GiB of the card. On 8 GB, the experts that fit in its place are worth more: 112 tok/s without it, 103 with it (RTX 5060)
function Test-Drafter([string]$Setting, [double]$CardGiB) { $Setting -in 'on', 'true' -or ($Setting -notin 'off', 'false' -and $CardGiB -ge 11) }

# GiB of RAM this file needs beside this card: the experts the card has no room for, 1 for the engine and the server, and the picture reader when it stays: 1.7 in RAM, or 2.1 on the card
function Get-RamNeed($Entry, [double]$CardGiB, [string]$Pictures) {
    $onCard = [math]::Max(0.0, $CardGiB - $TrunkGiB - $(if (Test-Drafter $Settings.drafter $CardGiB) { 1 } else { 0 }) - $(if ($Pictures -eq 'gpu') { 2.1 } else { 0 }))
    [math]::Round([math]::Max(0.0, $Entry.experts_gib - $onCard) + 1 + $(if ($Pictures -eq 'cpu') { 1.7 } else { 0 }), 1)
}
# What a PC with this much RAM can give it, the browser and the games closed
function Get-RamRoom([double]$RamGiB) { [math]::Max(0.0, $RamGiB - 8.5) }

# MiB of RAM for the conversations that wait while another one runs (config.json, "conversations_mib"), 10 KB per token. auto: by what the experts leave of the RAM, in GiB
function Get-ConversationMiB([string]$Setting, [double]$Spare) { if ($Setting -match '^\d+$') { [int]$Setting } elseif ($Setting -in 'off', 'false') { 0 } elseif ($Spare -ge 16) { 8192 } elseif ($Spare -ge 8) { 4096 } elseif ($Spare -ge 2.5) { 2048 } else { 1024 } }

# true once the server on this port has loaded the model
function Test-Loaded([int]$Port) {
    $ErrorActionPreference = 'Continue'
    "$(curl.exe -s -m 2 "http://127.0.0.1:$Port/health" 2>$null)" -match '"loaded":\s*true'
}

function Get-RamGiB { [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1) }
function Get-FreeRamGiB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }

# The processes of this folder, and only them: the server (it runs with data\run.json) and the engine (it is engine\antchonk.exe)
function Get-OurProcess {
    @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($RunFile, [StringComparison]::OrdinalIgnoreCase) -ge 0 } | ForEach-Object { [int]$_.ProcessId }) +
    @(Get-Process antchonk -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $Engine } | ForEach-Object { $_.Id })
}

function Read-Json([string]$Path) { Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
function Write-Json([string]$Path, $Value) { [IO.File]::WriteAllText($Path, ($Value | ConvertTo-Json -Depth 8), (New-Object Text.UTF8Encoding $false)) }
$Files = Read-Json (Join-Path $Here 'models.json')          # the model files this engine was made for
$Settings = Read-Json (Join-Path $Here 'config.json')
