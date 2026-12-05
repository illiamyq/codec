param(
    [int]$Frames = 10,
    [string]$ExePath
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force data\me | Out-Null
if (-not $ExePath) {
    $ExePath = @(".\build\Release\mycodec.exe", ".\build-ninja\mycodec.exe") |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
}
if (-not $ExePath -or -not (Test-Path $ExePath)) {
    throw "Nie znaleziono mycodec.exe; podaj sciezke przez -ExePath."
}
$exe = (Resolve-Path $ExePath).Path
$sizes = [ordered]@{ "70x50" = "70x50"; "360p" = "640x360"; "720p" = "1280x720"; "1080p" = "1920x1080" }
$failed = 0

foreach ($name in $sizes.Keys) {
    $size = $sizes[$name]
    $w, $h = $size -split "x" | ForEach-Object { [int]$_ }
    $full = "data\me\${name}_full.y4m"
    $ref = "data\me\${name}_ref.y4m"
    $curr = "data\me\${name}_curr.y4m"
    $mv = "data\me\${name}_mv.bin"
    & ffmpeg -y -v error -f lavfi -i "testsrc2=size=${size}:rate=30" -frames:v ($Frames + 1) -pix_fmt yuv420p -f yuv4mpegpipe $full
    & ffmpeg -y -v error -i $full -frames:v $Frames -f yuv4mpegpipe $ref
    & ffmpeg -y -v error -i $full -vf "trim=start_frame=1,setpts=PTS-STARTPTS" -f yuv4mpegpipe $curr
    & $exe me --algo fs --radius 16 --device cpu --json "data\me\${name}.json" $ref $curr $mv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "BLAD: $name"
        $failed++
        continue
    }
    $expected = 32 + $Frames * [math]::Ceiling($w / 16) * [math]::Ceiling($h / 16) * 8
    $actual = (Get-Item $mv).Length
    $cols = [math]::Ceiling($w / 16)
    $rows = [math]::Ceiling($h / 16)
    $expectedCand = ($cols * 33 - 32) * ($rows * 33 - 32) * $Frames
    $json = Get-Content "data\me\${name}.json" -Raw | ConvertFrom-Json
    $search = $json | Where-Object { $_.etap -eq "full_search" }
    if ($actual -eq $expected -and $search.kandydaci -eq $expectedCand) {
        Write-Host "OK: $name ($actual B, $($search.kandydaci) kandydatow, $($search.czas_ms) ms)"
    } else {
        Write-Host "BLAD: $name (bajty $actual/$expected, kandydaci $($search.kandydaci)/$expectedCand)"
        $failed++
    }
}
& ".\build\Release\test_me.exe"
if ($LASTEXITCODE -ne 0) { $failed++ }
exit $failed
