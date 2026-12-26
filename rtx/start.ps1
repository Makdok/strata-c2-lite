<#
Starts Mistral 5 Nano 95B-A7B: an OpenAI- and Anthropic-compatible server and a chat page on http://127.0.0.1:8093 (this PC only, no key).

  powershell -ExecutionPolicy Bypass -File .\start.ps1
  powershell -ExecutionPolicy Bypass -File .\stop.ps1

  -Effort low|high|max    how long the model thinks (its own default is high)
  -Port N                 another port
  -Context N              another context, prompt and answer together (at most 262144)
  -NoPictures             pictures are refused, for this start
  -Set NCX_X=1,NCX_Y=0    environment variables of the engine, for this start (list: HOW-IT-WORKS.md)
  -Wait N                 seconds to wait for the model (default 1800; a server that stops is noticed at once)

Permanent settings: config.json. The model file: setup.ps1. With 32 GB of RAM, close the browser and the games first.
#>
param(
    [ValidateSet('', 'low', 'high', 'max')][string]$Effort = '',
    [int]$Port = 0,
    [int]$Context = 0,
    [switch]$NoPictures,
    [string[]]$Set = @(),
    [int]$Wait = 1800
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
$server = Join-Path $Here '..\terminal\serve\server.py'
$stop = "powershell -ExecutionPolicy Bypass -File `"$Here\stop.ps1`""

# --- Can it start?
$local = if (Test-Path -LiteralPath $LocalFile) { Read-Json $LocalFile }
if (-not $local -or -not $local.card_gib -or -not (Test-Path -LiteralPath $VenvPython) -or -not (Test-Path -LiteralPath (Join-Path $Tokenizer 'tokenizer.json'))) { Write-Output 'Run setup.ps1 first (see README.md).'; exit 1 }
$pictures = if ($NoPictures) { '' } else { "$($local.pictures)" }
$drafter = if (Test-Drafter $Settings.drafter $local.card_gib) { "$($local.drafter)" } else { '' }
if ("$($Settings.drafter)" -in 'on', 'true' -and -not $drafter) { Write-Output 'NOTE: "drafter" is on in config.json, but its file is not there. To take it: setup.ps1 -Download' }
foreach ($f in @($local.model, $Engine, $server) + @($drafter, $pictures | Where-Object { $_ -and $_ -ne 'gguf' }) + @($CudaDlls | ForEach-Object { Join-Path $EngineDir $_ })) { if (-not (Test-Path -LiteralPath $f)) { Write-Output "Missing file: $f. Run setup.ps1 again."; exit 1 } }
if (Get-OurProcess) { Write-Output "Already running. To stop it: $stop"; exit 1 }

$cfg = $Settings
if ($Port -le 0) { $Port = $cfg.port }
if ($Context -le 0) { $Context = $cfg.context }
if ($Context -gt 262144) { Write-Output 'The context goes up to 262144 tokens.'; exit 1 }
if (-not $Effort) { $Effort = "$($cfg.reasoning_effort)" }
$taken = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($taken) { Write-Output "Port $Port is taken by $((Get-Process -Id $taken.OwningProcess -ErrorAction SilentlyContinue).ProcessName) (process $($taken.OwningProcess)). Choose another one: -Port N"; exit 1 }

# --- The server config of this start
$variables = [ordered]@{ NCX_PROFILE = (Join-Path $Here 'experts.profile') }
foreach ($p in $cfg.engine_env.PSObject.Properties) { $variables[$p.Name] = "$($p.Value)" }
foreach ($s in ($Set | ForEach-Object { $_ -split '[,;\s]+(?=NCX_)' } | Where-Object { $_ })) {
    if ($s -notmatch '^(NCX_[A-Z0-9_]+)=(.*)$') { Write-Output "Not understood: '$s'. Expected: NCX_NAME=value"; exit 1 }
    $variables[$Matches[1]] = $Matches[2].Trim()
}
$run = [ordered]@{
    arch = 'nemochonk'; family = 'nemochonk'; backend = 'cuda'; exe = $Engine; cwd = $EngineDir; log = $EngineLog; model = $local.model; tokenizer = $Tokenizer
    host = '127.0.0.1'; port = $Port; ctx = $Context; max_tokens = $cfg.max_tokens
}
foreach ($p in $cfg.server.PSObject.Properties) { $run[$p.Name] = $p.Value }
if ($Effort) { $run.reasoning_effort = $Effort }
$run.env = $variables
$run.args = @('--model', $local.model, '--ctx', "$Context", '--max-ctx', "$Context")
$options = @($cfg.engine_args | Where-Object { $null -ne $_ })
if ($drafter) { $options += '--dmtp5', $drafter }
$place = if ($pictures) { Get-PicturePlace $cfg.pictures } else { '' }
if ($place) { $options += '--vision', $pictures, '--vision-mode', $place }
$need = if ($local.experts_gib -gt 0) { Get-RamNeed $local $local.card_gib $place } else { 0 }
$spare = if ($need) { (Get-RamRoom $local.ram_gib) - $need } else { 0 }          # of the RAM, in GiB; 0 for a file that is not in models.json
$waiting = Get-ConversationMiB $cfg.conversations_mib $spare
if ($waiting -gt 0 -and $options -notcontains '--conversation-cache-mib') { $options += '--conversation-cache-mib', "$waiting" }
# All the experts on the card: nothing is borrowed for a long read, so the memory of its passes is taken once and for all
if ($local.experts_gib -gt 0 -and $local.card_gib -ge $local.experts_gib + 8) { $i = [array]::IndexOf($options, '--tmax'); if ($i -ge 0 -and $i + 1 -lt $options.Count) { $options[$i + 1] = '4096' } }
# Strata's server recognises the files of ISTA-DASLab and sizes the memory for its own engine. As the person's options, ours are left as they are; -1 and 0 let the engine measure
if ((Split-Path $local.model -Leaf) -match '^NemoChonk.*GSQ-RCO') { $run.user_args = $options + @('--ram-gib', '-1', '--vram-gib', '0') } else { $run.args += $options }
New-Item -ItemType Directory -Force $Data | Out-Null
Write-Json $RunFile $run
$saved = Join-Path $Data 'run.shared-settings.json'          # settings changed from the web page of an earlier run: config.json decides
if (Test-Path -LiteralPath $saved) { Remove-Item -LiteralPath $saved -Confirm:$false }
foreach ($l in $ServerLog, $EngineLog) { if (Test-Path -LiteralPath $l) { Move-Item -LiteralPath $l "$l.previous" -Force } }

$before = Get-CardMiB
$ram = Get-FreeRamGiB
Write-Json $StateFile @{ card_before = $before; port = $Port }
if ($before -gt 900) { Write-Output "WARNING: other programs already use $before MiB of the card. The model takes what is left and gets slower. Close the browser and the games for full speed." }
if ($ram -lt $need) { Write-Output "WARNING: $ram GiB of RAM free. Below about $need, part of the model stays on the disk and everything is slower." }

# --- Start, through cmd so that the server does not hold on to the output of whoever called this script
$keep = @{ LOCALAPPDATA = $env:LOCALAPPDATA }
foreach ($v in Get-ChildItem Env:NCX_*) { $keep[$v.Name] = $v.Value; Remove-Item "Env:$($v.Name)" }          # only the config and -Set count
$env:LOCALAPPDATA = $Data          # the server keeps its files here, away from an installed Strata
$begin = Get-Date
try {
    $command = "`"$VenvPython`" -X utf8 -I -B `"$server`" --engine strata --config `"$RunFile`" --host 127.0.0.1 --port $Port --no-api-key --offline > `"$ServerLog`" 2>&1"
    $p = Start-Process $env:ComSpec -ArgumentList "/d /s /c `"$command`"" -WindowStyle Hidden -WorkingDirectory $Here -PassThru
}
finally { foreach ($n in $keep.Keys) { Set-Item "Env:$n" $keep[$n] } }
Write-Output "Loading $($local.id) (20 to 90 seconds)..."
$url = "http://127.0.0.1:$Port"
$ready = $false
while (-not $ready -and -not $p.HasExited -and ((Get-Date) - $begin).TotalSeconds -lt $Wait) {
    Start-Sleep -Seconds 1
    $ready = Test-Loaded $Port
}
$took = [int]((Get-Date) - $begin).TotalSeconds
if (-not $ready) {
    Write-Output $(if ($p.HasExited) { "The server stopped while loading ($took s):" } else { "Not ready after $Wait s:" })
    foreach ($l in @($ServerLog, 12), @($EngineLog, 20)) { if (Test-Path -LiteralPath $l[0]) { Write-Output "--- $($l[0])"; Get-Content -LiteralPath $l[0] -Tail $l[1] -Encoding UTF8 } }
    $null = & (Join-Path $Here 'stop.ps1')
    exit 1
}
Write-Output "Ready in $took s. Chat page: $url   API: $url/v1   model: $($cfg.server.model_name)   context: $Context"
Write-Output "Card: $(Get-CardMiB) MiB in use ($before before). RAM free: $(Get-FreeRamGiB) GiB ($ram before)."
Write-Output "Logs: $ServerLog, $EngineLog"
Write-Output "Stop: $stop"
exit 0
