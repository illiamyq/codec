param([switch]$Update)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$exe = ".\build\Release\mycodec.exe"
$inFile = "tests\golden\in_70x50.rgb"
$expectedFile = "tests\golden\expected.txt"
$tmp = "build\check_out.mjpeg"
$cases = @(
    @{ name = "q75_default"; extra = @("--quality", "75") },
    @{ name = "q90_restart0"; extra = @("--quality", "90", "--restart", "0") },
    @{ name = "q50_restart2"; extra = @("--quality", "50", "--restart", "2") }
)
$failed = 0

foreach ($test in @("test_stages", "test_stream", "test_gpu")) {
    & ".\build\Release\$test.exe" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "BLAD: $test"
        $failed++
    } else {
        Write-Host "OK: $test"
    }
}

$expected = @{}
if (Test-Path $expectedFile) {
    foreach ($line in Get-Content $expectedFile) {
        $name, $hash = $line -split " "
        $expected[$name] = $hash
    }
}

$actual = @()
foreach ($case in $cases) {
    $extra = $case.extra
    & $exe encode --mode intra --device cpu @extra --size 70x50 --fps 30 $inFile $tmp | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "BLAD: $($case.name) (kodowanie)"
        $failed++
        continue
    }
    $decodeLog = & ffmpeg -v error -f mjpeg -i $tmp -f null - 2>&1 | Out-String
    if ($decodeLog.Trim().Length -gt 0) {
        Write-Host "BLAD: $($case.name) (dekodowanie FFmpeg)`n$decodeLog"
        $failed++
        continue
    }
    $hash = (Get-FileHash $tmp -Algorithm SHA256).Hash
    $actual += "$($case.name) $hash"
    if (-not $Update) {
        if ($expected[$case.name] -eq $hash) {
            Write-Host "OK: $($case.name)"
        } else {
            Write-Host "BLAD: $($case.name) (inny hash niz wzorzec)"
            $failed++
        }
    }
    foreach ($t in @(3, 16)) {
        & $exe encode --mode intra --device omp --threads $t @extra --size 70x50 --fps 30 $inFile $tmp | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "BLAD: $($case.name) (omp, $t watkow, kodowanie)"
            $failed++
            continue
        }
        $hashOmp = (Get-FileHash $tmp -Algorithm SHA256).Hash
        if ($hashOmp -eq $hash) {
            Write-Host "OK: $($case.name) (omp, $t watkow, identyczny z cpu)"
        } else {
            Write-Host "BLAD: $($case.name) (omp, $t watkow, inny wynik niz cpu)"
            $failed++
        }
    }
    foreach ($rle in @("gpu", "cpu")) {
        & $exe encode --mode intra --device cuda --rle $rle @extra --size 70x50 --fps 30 $inFile $tmp | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "BLAD: $($case.name) (cuda, rle $rle, kodowanie)"
            $failed++
            continue
        }
        if ((Get-FileHash $tmp -Algorithm SHA256).Hash -eq $hash) {
            Write-Host "OK: $($case.name) (cuda, rle $rle, identyczny z cpu)"
        } else {
            Write-Host "BLAD: $($case.name) (cuda, rle $rle, inny wynik niz cpu)"
            $failed++
        }
    }
}

if ($Update -and $failed -eq 0) {
    Set-Content $expectedFile $actual
    Write-Host "Zapisano wzorce: $expectedFile"
}
exit $failed