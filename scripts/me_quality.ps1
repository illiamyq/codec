param([string[]]$Names = @("70x50", "360p", "1080p"), [int]$Radius = 16)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$exe = ".\build\Release\mycodec.exe"
$failed = 0

foreach ($name in $Names) {
    $ref = "data\me\${name}_ref.y4m"
    $curr = "data\me\${name}_curr.y4m"
    $pred = "data\me\${name}_pred.y4m"
    $res = "data\me\${name}_res.y4m"
    $mv = "data\me\${name}_mv.bin"
    $jsonPath = "data\me\${name}_quality.json"
    & $exe me --algo fs --radius $Radius --device cpu --json $jsonPath --pred $pred --res $res $ref $curr $mv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "BLAD: $name (mycodec)"
        $failed++
        continue
    }
    $json = Get-Content $jsonPath -Raw | ConvertFrom-Json
    $ours = [double]($json | Where-Object { $_.etap -eq "psnr" }).psnr_y
    $zero = [double]($json | Where-Object { $_.etap -eq "psnr_bez_me" }).psnr_y
    Write-Host "$name : PSNR z ME $ours dB, bez ME $zero dB"
    & python scripts\me_psnr.py $curr $pred $jsonPath
    if ($LASTEXITCODE -ne 0) { $failed++ }
    $log = & ffmpeg -hide_banner -nostats -i $pred -i $curr -lavfi "[0:v][1:v]psnr" -f null - 2>&1 | Out-String
    if ($log -match "PSNR y:([\d\.]+)") {
        $ff = [double]$Matches[1]
        if ([math]::Abs($ff - $ours) -lt 0.001) {
            Write-Host "OK: ffmpeg $ff dB"
        } else {
            Write-Host "BLAD: ffmpeg $ff dB, mycodec $ours dB"
            $failed++
        }
    } else {
        Write-Host "BLAD: brak wyniku PSNR z ffmpeg"
        $failed++
    }
}
exit $failed
