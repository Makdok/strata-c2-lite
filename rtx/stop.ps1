# Stops the server started by start.ps1 and its engine, nothing else, then checks that the memory of the card came back.
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$used = Get-CardMiB
$ours = @(Get-OurProcess)
if (-not $ours) { Remove-Item -LiteralPath $StateFile -ErrorAction SilentlyContinue -Confirm:$false; Write-Output 'Not running.'; exit 0 }
foreach ($id in $ours) { Stop-Process -Id $id -Force -Confirm:$false -ErrorAction SilentlyContinue }          # the engine leaves with the server
for ($i = 0; $i -lt 100 -and (Get-OurProcess); $i++) { Start-Sleep -Milliseconds 300 }
$left = @(Get-OurProcess)
if ($left) { Write-Output "Not stopped: process $($left -join ', ') is still there."; exit 1 }

# Came back: at most 300 MiB more than before the start, or at least 90 % of what the start had taken
$before = if (Test-Path -LiteralPath $StateFile) { (Read-Json $StateFile).card_before } else { -1 }
Remove-Item -LiteralPath $StateFile -ErrorAction SilentlyContinue -Confirm:$false
if ($used -lt 0 -or $before -lt 0) { Write-Output 'Stopped.'; exit 0 }
for ($i = 0; $i -lt 30; $i++) {
    $now = Get-CardMiB
    if ($now -le $before + 300 -or ($used - $now) -ge 0.9 * ($used - $before)) { Write-Output "Stopped. Card: $now MiB in use ($used before the stop)."; exit 0 }
    Start-Sleep -Milliseconds 500
}
Write-Output "Stopped, but the card still has $now MiB in use ($used before the stop, $before before the start). See what uses it: nvidia-smi"
exit 1
