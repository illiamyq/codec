param(
    [string]$Reference = "data\testsrc_360p.rgb",
    [string]$Size = "640x360",
    [int]$Fps = 30,
    [int[]]$Qualities = @(30, 50, 70, 85, 95),
    [int[]]$QScales = @(2, 4, 8, 16, 24)
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
New-Item -ItemType Directory -Force results | Out-Null
$tmp = "build\rd_tmp.mjpeg"
$rows = @()

foreach ($q in $Qualities) {
    & .\build\Release\mycodec.exe encode --mode intra --device cpu --quality $q --size $Size --fps $Fps $Reference $tmp | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "mycodec nie zakodowal (jakosc $q)" }
    $psnr = & .\scripts\psnr.ps1 -Decoded $tmp -Reference $Reference -Size $Size -Fps $Fps
    $rows += [pscustomobject]@{ encoder = "mycodec"; param = "q$q"; bytes = (Get-Item $tmp).Length; psnr_db = $psnr }
}

foreach ($s in $QScales) {
    foreach ($huff in @("default", "optimal")) {
        & ffmpeg -y -v error -f rawvideo -pixel_format rgb24 -video_size $Size -framerate $Fps -i $Reference -c:v mjpeg -pix_fmt yuvj420p -q:v $s -huffman $huff -f mjpeg $tmp
        if ($LASTEXITCODE -ne 0) { throw "ffmpeg nie zakodowal (qscale $s, huffman $huff)" }
        $psnr = & .\scripts\psnr.ps1 -Decoded $tmp -Reference $Reference -Size $Size -Fps $Fps
        $rows += [pscustomobject]@{ encoder = "ffmpeg_huff_$huff"; param = "qs$s"; bytes = (Get-Item $tmp).Length; psnr_db = $psnr }
    }
}

$rows | Export-Csv results\rd_curve.csv -NoTypeInformation
$rows | Format-Table