param(
    [string]$Name = "1080p",
    [int]$Radius = 16,
    [int]$Repeats = 5,
    [int]$MaxThreads = [Environment]::ProcessorCount,
    [string[]]$Sweep = @("scalar", "avx2")
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force results | Out-Null
$exe = ".\build\Release\mycodec.exe"
$ref = "data\me\${Name}_ref.y4m"
$curr = "data\me\${Name}_curr.y4m"
$mv = "data\me\scaling_mv.bin"
$jsonPath = "data\me\scaling.json"

function Get-Quantile([double[]]$values, [double]$p) {
    $s = @($values | Sort-Object)
    $pos = ($s.Count - 1) * $p
    $lo = [math]::Floor($pos)
    $hi = [math]::Ceiling($pos)
    $s[$lo] + ($s[$hi] - $s[$lo]) * ($pos - $lo)
}

$configs = @()
foreach ($s in @("scalar", "auto", "sse2", "avx2")) { $configs += @{ simd = $s; device = "cpu"; threads = 1; times = @() } }
foreach ($s in $Sweep) {
    foreach ($t in 1..$MaxThreads) { $configs += @{ simd = $s; device = "omp"; threads = $t; times = @() } }
}

$expected = $null
for ($i = 0; $i -le $Repeats; $i++) {
    Write-Host "przebieg $i z $Repeats (0 = rozgrzewka)"
    foreach ($c in $configs) {
        $cli = @("me", "--radius", $Radius, "--device", $c.device, "--simd", $c.simd, "--json", $jsonPath)
        if ($c.device -eq "omp") { $cli += @("--threads", $c.threads) }
        $cli += @($ref, $curr, $mv)
        & $exe @cli | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "mycodec zakonczyl sie bledem" }
        $hash = (Get-FileHash $mv -Algorithm SHA256).Hash
        if ($null -eq $expected) { $expected = $hash }
        if ($hash -ne $expected) { throw "inne wektory: $($c.device) $($c.simd) $($c.threads)" }
        if ($i -gt 0) {
            $json = Get-Content $jsonPath -Raw | ConvertFrom-Json
            $c.times += [double]($json | Where-Object { $_.etap -eq "full_search" }).czas_ms
        }
    }
}

$base = @{}
foreach ($c in $configs) {
    if ($c.device -eq "cpu") { $base[$c.simd] = Get-Quantile $c.times 0.5 }
}
$rows = foreach ($c in $configs) {
    $median = Get-Quantile $c.times 0.5
    $speedup = $base[$c.simd] / $median
    [pscustomobject]@{
        rozdzielczosc = $Name
        promien = $Radius
        urzadzenie = $c.device
        simd = $c.simd
        watki = $c.threads
        mediana_ms = [math]::Round($median, 3)
        iqr_ms = [math]::Round((Get-Quantile $c.times 0.75) - (Get-Quantile $c.times 0.25), 3)
        przyspieszenie = [math]::Round($speedup, 3)
        efektywnosc = [math]::Round($speedup / $c.threads, 3)
        wzgledem_scalar = [math]::Round($base["scalar"] / $median, 3)
    }
}
$out = "results\me_scaling_${Name}_r${Radius}.csv"
$rows | Export-Csv $out -NoTypeInformation
$rows | Format-Table -AutoSize
Write-Host "OK: wektory identyczne we wszystkich konfiguracjach, zapisano $out"
