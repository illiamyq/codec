param(
    [Parameter(Mandatory)][string]$Label,
    [string]$Device = "cuda",
    [int]$Slots = 3,
    [string]$Rle = "gpu",
    [int]$Threads = 0,
    [string]$InputFile = "data\testsrc_1080p.rgb",
    [string]$Size = "1920x1080",
    [int]$Repeats = 5,
    [string]$OutCsv = "results\versions.csv"
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force results | Out-Null
$exe = ".\build\Release\mycodec.exe"
$out = "build\bench_out.mjpeg"
$jsonPath = "build\bench.json"

function Get-Quantile([double[]]$values, [double]$p) {
    $s = @($values | Sort-Object)
    $pos = ($s.Count - 1) * $p
    $lo = [math]::Floor($pos)
    $hi = [math]::Ceiling($pos)
    $s[$lo] + ($s[$hi] - $s[$lo]) * ($pos - $lo)
}

$runs = @()
for ($i = 0; $i -lt $Repeats; $i++) {
    $cli = @("encode", "--mode", "intra", "--device", $Device, "--preload", "--size", $Size, "--fps", 30, "--json", $jsonPath)
    if ($Device -eq "cuda") { $cli += @("--slots", $Slots, "--rle", $Rle) }
    if ($Device -ne "cpu" -and $Threads -gt 0) { $cli += @("--threads", $Threads) }
    $cli += @($InputFile, $out)
    & $exe @cli | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "mycodec zakonczyl sie bledem" }
    $json = Get-Content $jsonPath -Raw | ConvertFrom-Json
    $run = [ordered]@{}
    foreach ($r in $json) { $run[$r.etap] = [double]$r.czas_ms }
    $runs += ,$run
}

$rows = foreach ($stage in $runs[0].Keys) {
    $values = @($runs | ForEach-Object { $_[$stage] })
    [pscustomobject]@{
        etykieta = $Label
        urzadzenie = $Device
        szczeliny = $(if ($Device -eq "cuda") { $Slots } else { 0 })
        watki = $Threads
        etap = $stage
        mediana_ms = [math]::Round((Get-Quantile $values 0.5), 3)
        iqr_ms = [math]::Round((Get-Quantile $values 0.75) - (Get-Quantile $values 0.25), 3)
    }
}
$rows | Export-Csv $OutCsv -NoTypeInformation -Append
$rows | Where-Object { $_.etap -in @("h2d", "dct", "rle", "kompakcja", "d2h", "huffman", "calosc") } | Format-Table
