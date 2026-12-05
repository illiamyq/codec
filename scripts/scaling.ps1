param(
    [string]$InputFile = "data\testsrc_1080p.rgb",
    [string]$Size = "1920x1080",
    [int[]]$Threads = @(1, 2, 4, 8, 12, 16),
    [int]$Repeats = 5,
    [int]$Quality = 90,
    [int]$Restart = -1,
    [string]$OutCsv = "results\scaling_omp.csv"
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force results | Out-Null
$exe = ".\build\Release\mycodec.exe"
$out = "build\scaling_out.mjpeg"
$jsonPath = "build\scaling.json"
$Threads = @($Threads | Sort-Object)
if ($Threads[0] -ne 1) { throw "lista watkow musi zawierac 1" }

function Get-Quantile([double[]]$values, [double]$p) {
    $s = @($values | Sort-Object)
    $pos = ($s.Count - 1) * $p
    $lo = [math]::Floor($pos)
    $hi = [math]::Ceiling($pos)
    $s[$lo] + ($s[$hi] - $s[$lo]) * ($pos - $lo)
}

$rows = @()
foreach ($t in $Threads) {
    $runs = @()
    for ($i = 0; $i -lt $Repeats; $i++) {
        $cli = @("encode", "--mode", "intra", "--device", "omp", "--threads", $t, "--quality", $Quality, "--size", $Size, "--fps", 30, "--json", $jsonPath)
        if ($Restart -ge 0) { $cli += @("--restart", $Restart) }
        $cli += @($InputFile, $out)
        & $exe @cli | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "mycodec zakonczyl sie bledem (watki $t)" }
        $json = Get-Content $jsonPath -Raw | ConvertFrom-Json
        $run = [ordered]@{}
        $sum = 0.0
        foreach ($r in $json) {
            $run[$r.etap] = [double]$r.czas_ms
            if ($r.etap -ne "wczytanie" -and $r.etap -ne "zapis" -and $r.etap -ne "calosc") { $sum += [double]$r.czas_ms }
        }
        $run["suma_obliczen"] = $sum
        $runs += ,$run
    }
    foreach ($stage in $runs[0].Keys) {
        $values = @($runs | ForEach-Object { $_[$stage] })
        $q1 = Get-Quantile $values 0.25
        $med = Get-Quantile $values 0.5
        $q3 = Get-Quantile $values 0.75
        $rows += [pscustomobject]@{ watki = $t; etap = $stage; mediana_ms = $med; iqr_ms = ($q3 - $q1) }
    }
}

$base = @{}
foreach ($r in ($rows | Where-Object { $_.watki -eq 1 })) { $base[$r.etap] = $r.mediana_ms }

$result = foreach ($r in $rows) {
    $speedup = if ($r.mediana_ms -gt 0) { $base[$r.etap] / $r.mediana_ms } else { 0 }
    [pscustomobject]@{
        watki = $r.watki
        etap = $r.etap
        mediana_ms = [math]::Round($r.mediana_ms, 3)
        iqr_ms = [math]::Round($r.iqr_ms, 3)
        przyspieszenie = [math]::Round($speedup, 2)
        efektywnosc = [math]::Round($speedup / $r.watki, 2)
    }
}
$result | Export-Csv $OutCsv -NoTypeInformation
$result | Where-Object { $_.etap -eq "suma_obliczen" } | Format-Table
$result | Where-Object { $_.watki -eq $Threads[-1] } | Format-Table