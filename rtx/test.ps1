<#
Checks this engine on your card, measures it, and writes a short report to paste. 5 to 10 minutes.

  powershell -ExecutionPolicy Bypass -File .\test.ps1

Stop the model first (stop.ps1), and close the games and the browser. It does this:
  [1] Same answers?   28,000 tokens are read twice, by the kernels of Strata and by those of this fork, and the answers are compared
  [2] Speeds          both read 4,096 and 32,768 tokens, then write 128, without the drafter
  [3] The server      as a chat client sees it, with the drafter on a card of 11 GB or more; then a picture, when the picture reader is there

  -Quick          [3] only, about 2 minutes
  -NoPictures     without the picture reader

The report has the name of the card, the processor and the Windows build, no name of person, PC or folder. The logs stay in data\test-<time>\.
#>
param([switch]$Quick, [switch]$NoPictures)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
$local = if (Test-Path -LiteralPath $LocalFile) { Read-Json $LocalFile }
if (-not $local -or -not $local.card_gib -or -not (Test-Path -LiteralPath $VenvPython) -or -not (Test-Path -LiteralPath $Engine)) { Write-Output 'Run setup.ps1 first (see README.md).'; exit 1 }
if (Get-OurProcess) { Write-Output "The model is running. Stop it first: powershell -ExecutionPolicy Bypass -File `"$Here\stop.ps1`""; exit 1 }
$cfg = $Settings
$out = Join-Path $Data "test-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Force $out | Out-Null
$report = Join-Path $out 'report.txt'
function Say([string]$Text) { Write-Output $Text; [IO.File]::AppendAllText($report, "$Text`r`n") }

# Strata's kernels: all the parts of this fork off
$strata = @{}
foreach ($n in 'XW', 'TRUNK', 'TRUNK_SMALL', 'CPU', 'STEP', 'CACHE', 'XPP', 'GDP', 'ONE_SORT', 'TPP', 'DPP', 'ASSIST') { $strata["NCX_C2_$n"] = '0' }

# One run of the engine, with the settings of the server. Its lines on the error stream go to <name>.log
function Invoke-Engine([string]$Name, [string[]]$Arguments, [hashtable]$Switches) {
    $old = @{}
    $set = @{ NCX_PROFILE = (Join-Path $Here 'experts.profile') }
    foreach ($p in $cfg.engine_env.PSObject.Properties) { $set[$p.Name] = "$($p.Value)" }
    foreach ($k in $Switches.Keys) { $set[$k] = $Switches[$k] }
    foreach ($v in Get-ChildItem Env:NCX_*) { $old[$v.Name] = $v.Value; Remove-Item "Env:$($v.Name)" }
    try {
        foreach ($k in $set.Keys) { Set-Item "Env:$k" $set[$k] }
        $line = (@($Arguments[0], '--model', $local.model, '--ctx', '65536', '--kv', 'bf16', '--tmax', '64', '--vram-reserve-mib', '1024') + $Arguments[1..99] | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join ' '
        $p = Start-Process $Engine -ArgumentList $line -WorkingDirectory $EngineDir -WindowStyle Hidden -PassThru -RedirectStandardOutput "$out\$Name.txt" -RedirectStandardError "$out\$Name.log"
        $null = $p.Handle          # without this line, Windows PowerShell forgets the exit code
        $p.WaitForExit()
    }
    finally { foreach ($k in $set.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }; foreach ($k in $old.Keys) { Set-Item "Env:$k" $old[$k] } }
    if ($p.ExitCode -ne 0) { Say "$Name`: the engine stopped with code $($p.ExitCode). Its last lines:"; Get-Content -LiteralPath "$out\$Name.log" -Tail 8 | ForEach-Object { Say "  $_" }; exit 1 }
}
function Invoke-Kit([string]$Script, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    & $VenvPython -X utf8 -I -B (Join-Path $Here $Script) @Arguments 2>&1 | ForEach-Object { "$_" }
}
function Get-Number([string]$Name, [string]$Pattern) {
    $dot = [Globalization.CultureInfo]::InvariantCulture          # the same report in every language of Windows
    $m = Select-String -LiteralPath "$out\$Name.log" -Pattern $Pattern | Select-Object -Last 1
    if ($m) { [string]::Format($dot, '{0,11:N1}', [double]::Parse($m.Matches[0].Groups[1].Value, $dot)) } else { '          ?' }
}

$engineId = (Get-FileHash -LiteralPath $Engine -Algorithm SHA256).Hash.Substring(0, 12).ToLower()
Say "engine $engineId ($(if (Test-Path -LiteralPath $ArchFile) { "$(Get-Content -LiteralPath $ArchFile -TotalCount 1)".Trim() })), file $($local.id), $(if ($local.drafter -and (Test-Drafter $cfg.drafter $local.card_gib)) { 'drafter' } else { 'no drafter' }), $(if ($local.pictures -and -not $NoPictures) { 'pictures' } else { 'no pictures' })"

if (-not $Quick) {
    # --- [1]
    $null = Invoke-Kit 'verify\make_prompts.py' "$out\prompts.json"
    if (-not (Test-Path -LiteralPath "$out\prompts.json")) { Write-Output 'The texts could not be made.'; exit 1 }
    Write-Output '[1] 28,000 tokens, by the kernels of Strata, then by those of this fork...'
    Invoke-Engine 'answers-strata' @('golden', '--prompts', "$out\prompts.json", '--out', "$out\strata") $strata
    Invoke-Engine 'answers-fork' @('golden', '--prompts', "$out\prompts.json", '--out', "$out\fork") @{}
    Say "answers: $(Invoke-Kit 'check.py' 'answers', "$out\prompts.json", "$out\strata", "$out\fork")"
    Remove-Item -LiteralPath "$out\strata", "$out\fork" -Recurse -Force -Confirm:$false

    # --- [2]
    $null = Invoke-Kit 'verify\make_prompts.py' "$out\long.json", '--tokens', '1000,34000'          # it writes after the short one
    Write-Output '[2] speeds, without the drafter...'
    $speed = @('bench', '--prompts', "$out\long.json", '--ids', '2048,4096,32768', '--gen', '128')
    Invoke-Engine 'speed-strata' ($speed + @('--out', "$out\speed-strata.json")) $strata
    Invoke-Engine 'speed-fork' ($speed + @('--out', "$out\speed-fork.json")) @{}
    Say ''
    Say 'tokens per second      read 4096  read 32768       write'
    foreach ($r in @('Strata', 'speed-strata'), @('this fork', 'speed-fork')) {
        Say "$($r[0].PadRight(19)) $(Get-Number $r[1] 'prefill 4096 tokens: .* = ([0-9.]+) tok') $(Get-Number $r[1] 'prefill 32768 tokens: .* = ([0-9.]+) tok') $(Get-Number $r[1] 'decode .* = ([0-9.]+) tok')"
    }
    Say ''
}

# --- [3]
Write-Output '[3] the server...'
$start = & (Join-Path $Here 'start.ps1') -NoPictures:$NoPictures
$start | ForEach-Object { "$_" } | Set-Content -LiteralPath "$out\start.txt" -Encoding UTF8
if (-not (Test-Loaded $cfg.port)) { Say 'The server did not start:'; $start | Select-Object -Last 12 | ForEach-Object { Say "  $_" }; exit 1 }
try {
    Invoke-Kit 'bench.py' '--url', "http://127.0.0.1:$($cfg.port)" | ForEach-Object { if ($_ -match '^(\||Card:|.* GB, driver )') { Say $_ } else { Write-Output $_ } }
    if ($local.pictures -and -not $NoPictures) { Say "picture: $(Invoke-Kit 'check.py' 'picture', "http://127.0.0.1:$($cfg.port)")" }
}
finally { $null = & (Join-Path $Here 'stop.ps1') }

Write-Output ''
Write-Output "Please paste this back (it is also in $report):"
Write-Output ''
Get-Content -LiteralPath $report -Encoding UTF8
exit 0
