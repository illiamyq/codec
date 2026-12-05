param(
    [string]$Label = "v3",
    [string[]]$Names = @("360p", "720p", "1080p"),
    [int[]]$Radii = @(8, 16, 32),
    [int]$Repeats = 5
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force results | Out-Null
$exe = ".\build\Release\mycodec.exe"
$jsonPath = "data\me\gpu.json"
$out = "results\me_gpu.csv"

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
foreach ($name in $Names) {
    foreach ($radius in $Radii) {
        $ref = "data\me\${name}_ref.y4m"
        $curr = "data\me\${name}_curr.y4m"
        $cpuMv = "data\me\gpu_ref_mv.bin"
        $gpuMv = "data\me\gpu_mv.bin"
        & $exe me --radius $radius --device omp --simd avx2 --json $jsonPath $ref $curr $cpuMv
        if ($LASTEXITCODE -ne 0) { throw "referencja CPU zakonczyla sie bledem" }
        $expected = (Get-FileHash $cpuMv -Algorithm SHA256).Hash
        $runs = @()
        for ($i = 0; $i -le $Repeats; $i++) {
            & $exe me --radius $radius --device cuda --json $jsonPath $ref $curr $gpuMv
            if ($LASTEXITCODE -ne 0) { throw "cuda zakonczyla sie bledem ($name, R=$radius)" }
            if ((Get-FileHash $gpuMv -Algorithm SHA256).Hash -ne $expected) { throw "inne wektory niz CPU ($name, R=$radius)" }
            if ($i -gt 0) {
                $run = @{}
                foreach ($r in (Get-Content $jsonPath -Raw | ConvertFrom-Json)) { $run[$r.etap] = [double]$r.czas_ms }
                $runs += ,$run
            }
        }
        foreach ($stage in @("h2d", "full_search", "d2h", "calosc")) {
            $values = @($runs | ForEach-Object { $_[$stage] })
            $rows += [pscustomobject]@{
                etykieta = $Label
                rozdzielczosc = $name
                promien = $radius
                etap = $stage
                mediana_ms = [math]::Round((Get-Quantile $values 0.5), 3)
                iqr_ms = [math]::Round((Get-Quantile $values 0.75) - (Get-Quantile $values 0.25), 3)
            }
        }
        Write-Host "OK: $name R=$radius (wektory identyczne z CPU)"
    }
}
$rows | Export-Csv $out -NoTypeInformation -Append
$rows | Format-Table -AutoSize
Write-Host "Zapisano: $out"
