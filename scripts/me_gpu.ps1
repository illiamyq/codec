param(
    [string[]]$Kernels = @("global", "shared", "vsad"),
    [string[]]$Names = @("360p", "720p", "1080p"),
    [int[]]$Radii = @(8, 16, 32),
    [int]$Repeats = 5
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force results | Out-Null
$exe = ".\build\Release\mycodec.exe"
$jsonPath = "data\me\gpu.json"
$out = "results\me_gpu_kernels.csv"
$labels = @{ global = "v3"; shared = "v4"; vsad = "v5" }

function Get-Quantile([double[]]$values, [double]$p) {
    $s = @($values | Sort-Object)
    $pos = ($s.Count - 1) * $p
    $lo = [math]::Floor($pos)
    $hi = [math]::Ceiling($pos)
    $s[$lo] + ($s[$hi] - $s[$lo]) * ($pos - $lo)
}

& ".\build\Release\test_me_gpu.exe"
if ($LASTEXITCODE -ne 0) { throw "test_me_gpu nie przeszedl" }

$rows = @()
$summary = @()
foreach ($name in $Names) {
    foreach ($radius in $Radii) {
        $ref = "data\me\${name}_ref.y4m"
        $curr = "data\me\${name}_curr.y4m"
        $cpuMv = "data\me\gpu_ref_mv.bin"
        $gpuMv = "data\me\gpu_mv.bin"
        & $exe me --radius $radius --device omp --simd avx2 --json $jsonPath $ref $curr $cpuMv
        if ($LASTEXITCODE -ne 0) { throw "referencja CPU zakonczyla sie bledem" }
        $expected = (Get-FileHash $cpuMv -Algorithm SHA256).Hash
        $runs = @{}
        foreach ($k in $Kernels) { $runs[$k] = @() }
        for ($i = 0; $i -le $Repeats; $i++) {
            foreach ($k in $Kernels) {
                & $exe me --radius $radius --device cuda --kernel $k --json $jsonPath $ref $curr $gpuMv
                if ($LASTEXITCODE -ne 0) { throw "cuda zakonczyla sie bledem ($k, $name, R=$radius)" }
                if ((Get-FileHash $gpuMv -Algorithm SHA256).Hash -ne $expected) { throw "inne wektory niz CPU ($k, $name, R=$radius)" }
                if ($i -gt 0) {
                    $run = @{}
                    foreach ($r in (Get-Content $jsonPath -Raw | ConvertFrom-Json)) { $run[$r.etap] = [double]$r.czas_ms }
                    $runs[$k] += ,$run
                }
            }
        }
        $line = [ordered]@{ rozdzielczosc = $name; promien = $radius }
        foreach ($k in $Kernels) {
            foreach ($stage in @("h2d", "full_search", "d2h", "calosc")) {
                $values = @($runs[$k] | ForEach-Object { $_[$stage] })
                $median = [math]::Round((Get-Quantile $values 0.5), 3)
                $rows += [pscustomobject]@{
                    etykieta = $labels[$k]
                    kernel = $k
                    rozdzielczosc = $name
                    promien = $radius
                    etap = $stage
                    mediana_ms = $median
                    iqr_ms = [math]::Round((Get-Quantile $values 0.75) - (Get-Quantile $values 0.25), 3)
                }
                if ($stage -eq "full_search") { $line["${k}_ms"] = $median }
            }
        }
        $summary += [pscustomobject]$line
        Write-Host "OK: $name R=$radius (wektory identyczne z CPU)"
    }
}
$rows | Export-Csv $out -NoTypeInformation
$summary | Format-Table -AutoSize
Write-Host "Zapisano: $out"
