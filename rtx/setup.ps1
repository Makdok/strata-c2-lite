<#
Prepares this PC to run Mistral 5 Nano 95B-A7B. Everything stays in this folder: no administrator rights, nothing installed in Windows.

  powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Download

It looks at the card and the RAM, chooses the model file that suits them, downloads it (29 to 43 GB in all) and checks it, then gets the rest
ready. It can be run again at any time: what is already there is kept, and a download that was cut goes on from where it stopped.

  -Model NAME     another file than the one chosen: IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS or C2-Lite (from the closest to the original
                  model to the smallest). Or the path of a file you already have
  -Folder PATH    where the model files are, or go (default: the folder models, here)
  -NoPictures     without the picture reader, a file of 1.7 GB. It takes no memory between two pictures
  -CheckHash      also compare the files that were not downloaded by this script with the published SHA-256 (minutes)
  -Python PATH    the python.exe to use, 3.10 or newer, 64-bit (default: the one of this PC, else a private one from nuget.org, 15 MB)
#>
param(
    [string]$Model = '',
    [string]$Folder = '',
    [switch]$Download,
    [switch]$NoPictures,
    [switch]$CheckHash,
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
$PythonPackage = '3.13.17', 'dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5'          # nuget.org/packages/python, from the Python Software Foundation

function Stop-Setup([string]$Text) { Write-Output "STOPPED: $Text"; exit 1 }
function Invoke-Python([string]$What, [string[]]$Arguments) {
    & $VenvPython @Arguments
    if ($LASTEXITCODE -ne 0) { Stop-Setup "$What failed (code $LASTEXITCODE), see the lines above." }
}
function Get-Sha([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }

if (Get-OurProcess) { Stop-Setup "the model is running. Stop it first: & `"$Here\stop.ps1`"" }
New-Item -ItemType Directory -Force $Data, $EngineDir | Out-Null
$local = if (Test-Path -LiteralPath $LocalFile) { Read-Json $LocalFile }

# --- The PC. Only a missing card stops the setup: the rest is said, and the person decides.
$cards = Get-Cards
if (-not $cards) { Stop-Setup $(if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { 'nvidia-smi lists no card. Is the NVIDIA driver working?' } else { 'nvidia-smi was not found. An NVIDIA card and its driver are needed.' }) }
foreach ($c in $cards) { Write-Output "Card: $($c.name), $($c.gib) GiB, compute capability $($c.cap), driver $($c.driver)" }
$card = @($cards)[[math]::Min((Get-CardNumber), @($cards).Count - 1)]
$driver = $card.driver -as [version]
if ($driver -and $driver -lt [version]'576.57') { Write-Output 'WARNING: a driver older than 576.57 was never tried. Update it: https://www.nvidia.com/drivers' }
if (@($cards).Count -gt 1) { Write-Output "NOTE: several cards, one is used: $($card.name). To choose, type this before setup.ps1 and start.ps1, with the number of the line above, from 0:"; Write-Output '      $env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"; $env:CUDA_VISIBLE_DEVICES = "1"' }
$ram = Get-RamGiB
Write-Output "RAM: $ram GiB"
if (-not (Get-CimInstance Win32_PageFileUsage)) { Write-Output 'WARNING: Windows has no page file. It counts the memory of the card too, so 32 GB of RAM may not be enough without one.' }
$guard = try { "$((Get-MpComputerStatus -ErrorAction Stop).SmartAppControlState)" } catch { '' }
if ($guard -eq 'On') { Write-Output 'WARNING: Smart App Control is on. It blocks programs that are not signed, and this engine is not. See README.md, "When something goes wrong".' }

# --- The engine, before a long download
if (-not (Test-Path -LiteralPath $Engine)) { Stop-Setup "No engine in $EngineDir.`n         Take the ready-made zip from the Releases page of this repository, or build it: .\build.ps1 (see README.md)." }
$arch = if (Test-Path -LiteralPath $ArchFile) { "$(Get-Content -LiteralPath $ArchFile -TotalCount 1)".Trim() } else { '120a' }
$needs = $arch -split '[^0-9a-z]+' | ForEach-Object { ($_ -replace '^(\d+)(\d)[a-z]?$', '$1.$2') -as [version] } | Where-Object { $_ } | Sort-Object | Select-Object -First 1
if ($needs -and $card.cap -and $card.cap -lt $needs) { Stop-Setup "this engine needs a card of compute capability $needs or more (8.6 is RTX 30, 8.9 RTX 40, 12.0 RTX 50)." }

# --- Which model file? The closest to the original among those the card and the RAM can hold together
$place = if ($NoPictures) { '' } else { Get-PicturePlace $Settings.pictures }
$room = Get-RamRoom $ram
$candidates = @($Files.models | Where-Object { $_.chosen -ne $false })
$fits = @($candidates | Where-Object { (Get-RamNeed $_ $card.gib $place) -le $room })
$choice = if ($fits) { $fits[0] } else { $Files.models | Where-Object { $_.id -eq 'IQ2_XXS' } }
$entry = $null; $path = ''
if (-not $Model -and -not $Folder -and $local -and $local.model -and (Test-Path -LiteralPath $local.model -PathType Leaf)) { $Model = $local.model }          # as last time
if ($Model) {
    $entry = $Files.models | Where-Object { $_.id -eq $Model } | Select-Object -First 1
    if (-not $entry) {
        if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) { Stop-Setup "`"$Model`" is neither a file nor one of these names: $(($Files.models | ForEach-Object { $_.id }) -join ', ')" }
        $path = (Resolve-Path -LiteralPath $Model).ProviderPath
        $entry = $Files.models | Where-Object { $_.file -eq (Split-Path $path -Leaf) } | Select-Object -First 1
        if (-not $entry) { $entry = $Files.models | Where-Object { $_.bytes -eq (Get-Item -LiteralPath $path).Length } | Select-Object -First 1 }
        if (-not $entry) { Write-Output 'WARNING: this file is not one of those the engine was checked with (models.json).' }
    }
}
else { $entry = $choice }
$Folder = if ($Folder) { $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Folder) } elseif ($path) { Split-Path $path } elseif ($local -and $local.folder) { $local.folder } else { Join-Path $Here 'models' }
if (-not $path) { $path = Join-Path $Folder $entry.file }
$letters = [Text.Encoding]::Default          # the letters of the language of Windows: the engine opens its files with these only
foreach ($p in $Here, $path) { if ($letters.GetString($letters.GetBytes($p)) -ne $p) { Stop-Setup "the engine cannot open a path with these letters: $p`n         Move it to a folder with a plain name." } }
if ($entry) {
    $need = Get-RamNeed $entry $card.gib $place
    Write-Output "Model file: $($entry.id), $([math]::Round($entry.bytes / 1e9, 1)) GB$(if ($entry.same_choice) { ", same first choice as the original model for $($entry.same_choice) of the tokens" })"
    if ($need -gt $room) { Write-Output "WARNING: $($entry.id) asks for about $need GiB of RAM beside this card, and this PC can give some $([math]::Round($room, 1)). Part of it will stay on the disk: right answers, but slow.$(if ($entry.id -ne $choice.id) { " The file for this PC is $($choice.id)." })" }
    elseif ($entry.id -eq $choice.id) { Write-Output "            the closest to the original that this card and this RAM hold$(if ($fits.Count -gt 1) { ". Smaller ones write a little faster: $((@($fits | Select-Object -Skip 1) | ForEach-Object { $_.id }) -join ', ')" })" }
    if ($place -in 'cpu', 'gpu') {
        $better = $candidates | Where-Object { (Get-RamNeed $_ $card.gib '') -le $room } | Select-Object -First 1
        if ($better -and $better.id -ne $choice.id) { Write-Output "NOTE: with `"pictures`": `"auto`" in config.json, $($better.id) fits, closer to the original." }
    }
    # IQ2_S loses much less than IQ2_XXS in long programming tasks, and the experts it leaves on the disk are those that nearly nothing asks for
    $closer = $candidates | Where-Object { $_.id -eq 'IQ2_S' }
    $over = [math]::Round((Get-RamNeed $closer $card.gib $place) - $room, 1)
    if ($entry.id -eq 'IQ2_XXS' -and $choice.id -eq 'IQ2_XXS' -and $over -gt 0 -and $over -le 2.5) {
        Write-Output "NOTE: IQ2_S also runs here when the disk is an NVMe SSD: closer to the original, above all in long programming tasks, but slower, since about $over GiB of it stay on the disk."
        Write-Output '      RTX 5060 8 GB with 32 GB of RAM: it writes 78 tokens per second instead of 112. To take it: -Model IQ2_S'
    }
}

# --- The files: the model, its drafter (inside the C2-Lite file, apart for the others), the picture reader
function Get-ModelFile($Item, [string]$To) {
    if (Test-Path -LiteralPath $To -PathType Leaf) {
        $bytes = (Get-Item -LiteralPath $To).Length
        if ($bytes -ne $Item.bytes) { Stop-Setup "$To has $bytes bytes, $($Item.bytes) expected. The download is not complete, or its author published a new version." }
        if ($CheckHash) { Write-Output "SHA-256 of $($Item.file)..."; if ((Get-Sha $To) -ne $Item.sha256) { Stop-Setup "the SHA-256 of $To is not the published one. Delete the file and download it again." } }
        return
    }
    if (-not $Download) { Stop-Setup "$($Item.file) is not in $(Split-Path $To).`n         Run this again with -Download, or take it from https://huggingface.co/$($Item.repo)" }
    New-Item -ItemType Directory -Force (Split-Path $To) | Out-Null
    $part = "$To.part"
    $have = if (Test-Path -LiteralPath $part) { (Get-Item -LiteralPath $part).Length } else { 0 }
    $free = try { ([IO.DriveInfo](Split-Path $To -Qualifier)).AvailableFreeSpace } catch { $null }
    if ($null -ne $free -and $free -lt $Item.bytes - $have + 2GB) { Stop-Setup "$(Split-Path $To -Qualifier) has $([math]::Round($free / 1e9)) GB free, $([math]::Round(($Item.bytes - $have) / 1e9 + 2)) needed for $($Item.file). Choose another folder: -Folder D:\models" }
    Write-Output "Downloading $($Item.file), $([math]::Round($Item.bytes / 1e9, 1)) GB, from huggingface.co/$($Item.repo)..."
    $stuck = 0
    while ($have -lt $Item.bytes) {
        $ErrorActionPreference = 'Continue'
        & curl.exe -L --fail --connect-timeout 30 --speed-limit 1000 --speed-time 60 -C - -o $part "https://huggingface.co/$($Item.repo)/resolve/main/$($Item.file)" | Out-Host
        $ErrorActionPreference = 'Stop'
        $now = if (Test-Path -LiteralPath $part) { (Get-Item -LiteralPath $part).Length } else { 0 }
        $stuck = if ($now -gt $have) { 0 } else { $stuck + 1 }
        $have = $now
        if ($stuck -ge 5) { Stop-Setup 'the download does not go on. Run the same command later: it starts again from where it stopped.' }
        if ($have -lt $Item.bytes) { Start-Sleep -Seconds 5 }
    }
    Write-Output 'Checking its SHA-256...'
    if ($have -ne $Item.bytes -or (Get-Sha $part) -ne $Item.sha256) { Remove-Item -LiteralPath $part -Confirm:$false; Stop-Setup "$($Item.file) is not the published file. It was deleted: run this again." }
    Move-Item -LiteralPath $part -Destination $To
}
if ($entry) { Get-ModelFile $entry $path }
$drafter = ''; $reader = ''
$drafts = Test-Drafter $Settings.drafter $card.gib
if (-not $drafts) { Write-Output "Drafter: not used$(if ("$($Settings.drafter)" -notin 'off', 'false') { ' on this card, the experts that fit in its place are worth more' }) (config.json, `"drafter`")." }
if ($entry -and $entry.id -eq 'C2-Lite') { $drafter = 'gguf' }
else {
    $drafter = Join-Path $Folder $Files.drafter.file
    if ($drafts -and ($Download -or (Test-Path -LiteralPath $drafter))) { Get-ModelFile $Files.drafter $drafter }
    else { if ($drafts) { Write-Output "NOTE: $($Files.drafter.file) is not in $Folder. -Download brings it (1.1 GB)." }; $drafter = '' }
}
if ($place) {
    $reader = Join-Path $Folder $Files.pictures.file
    if ($Download -or (Test-Path -LiteralPath $reader)) { Get-ModelFile $Files.pictures $reader }
    else { Write-Output "NOTE: no pictures: $($Files.pictures.file) is not in $Folder. -Download brings it (1.7 GB)."; $reader = '' }
}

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
    if ($Python -and -not $found) { Stop-Setup "$Python is not a 64-bit Python 3.10 or newer." }
    if (-not $found) {
        Write-Output "Python: none on this PC, a private one from nuget.org ($($PythonPackage[0]), 15 MB)..."
        $zip = Join-Path $Data 'python.zip'
        & curl.exe -L --fail --silent --show-error --retry 5 -o $zip "https://api.nuget.org/v3-flatcontainer/python/$($PythonPackage[0])/python.$($PythonPackage[0]).nupkg"
        if ($LASTEXITCODE -ne 0 -or (Get-Sha $zip) -ne $PythonPackage[1]) { Stop-Setup 'the download of Python failed. One way: winget install Python.Python.3.13, then open a new terminal.' }
        Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $Data 'python') -Force
        Remove-Item -LiteralPath $zip -Confirm:$false
        $found = Join-Path $Data 'python\tools\python.exe'
    }
    Write-Output "Python: $found, environment in $Here\.venv"
    & $found -I -m venv (Join-Path $Here '.venv')
    if ($LASTEXITCODE -ne 0) { Stop-Setup "python -m venv failed (code $LASTEXITCODE)." }
}
Invoke-Python 'pip install' @('-I', '-m', 'pip', 'install', '--disable-pip-version-check', '-q', '-r', (Join-Path $Here '..\terminal\requirements.txt'))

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

# --- The tokenizer, from the model file
Write-Output 'Tokenizer from the model file...'
Invoke-Python 'The tokenizer' @('-X', 'utf8', '-I', '-B', (Join-Path $Here 'tokenizer_from_gguf.py'), $path, $Tokenizer)
Write-Json $LocalFile ([ordered]@{ model = $path; id = $(if ($entry) { $entry.id } else { '' }); experts_gib = $(if ($entry) { $entry.experts_gib } else { 0 }); drafter = $drafter; pictures = $reader; folder = $Folder; card = $card.name; card_gib = $card.gib; ram_gib = $ram })

Write-Output ''
Write-Output "Ready$(if ($reader) { ', pictures included' }). Close the games, and the browser too when the PC has 32 GB of RAM or less. Then:"
Write-Output "  start:   powershell -ExecutionPolicy Bypass -File `"$Here\start.ps1`""
Write-Output "  stop:    powershell -ExecutionPolicy Bypass -File `"$Here\stop.ps1`""
Write-Output "  measure: powershell -ExecutionPolicy Bypass -File `"$Here\test.ps1`""
exit 0
