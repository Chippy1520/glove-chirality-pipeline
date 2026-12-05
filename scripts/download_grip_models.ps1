[CmdletBinding()]
param(
    [string]$Tag = 'v1.0.0-factory-v6',
    [string]$OwnerRepo = 'Chippy1520/glove-chirality-pipeline',
    [string]$Destination = 'checkpoints/production'
)
$ErrorActionPreference = 'Stop'
$dest = if ([System.IO.Path]::IsPathRooted($Destination)) { $Destination } else { Join-Path (Get-Location).Path $Destination }
New-Item -ItemType Directory -Path $dest -Force | Out-Null
$names = @('layer1_glove_seg.pt', 'layer2_chirality.pt', 'SHA256SUMS.txt')
foreach ($name in $names) {
    $url = "https://github.com/$OwnerRepo/releases/download/$Tag/$name"
    $target = Join-Path $dest $name
    Write-Host "Downloading $name ..."
    Invoke-WebRequest -Uri $url -OutFile $target -MaximumRedirection 10
    if ((Get-Item $target).Length -eq 0) { throw "Empty download: $name" }
}
$sumfile = Join-Path $dest 'SHA256SUMS.txt'
$sumlines = Get-Content $sumfile
foreach ($name in @('layer1_glove_seg.pt', 'layer2_chirality.pt')) {
    $matched = @($sumlines | Where-Object { $_ -match ('\s\*?' + [regex]::Escape($name) + '$') })
    if ($matched.Count -ne 1) { throw "Checksum entry missing or duplicated for $name" }
    $expected = ($matched[0] -split '\s+')[0].ToUpperInvariant()
    if ($expected -notmatch '^[A-F0-9]{64}$') { throw "Invalid SHA256 for $name" }
    $actual = (Get-FileHash (Join-Path $dest $name) -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($actual -ne $expected) { throw "Checksum FAILED for $name; do not use this download." }
    Write-Host "Verified $name ($actual)" -ForegroundColor Green
}
Write-Host "Models downloaded and verified at $dest" -ForegroundColor Green
