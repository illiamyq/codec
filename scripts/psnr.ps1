param(
    [Parameter(Mandatory)][string]$Decoded,
    [Parameter(Mandatory)][string]$Reference,
    [Parameter(Mandatory)][string]$Size,
    [int]$Fps = 30
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$w, $h = $Size -split "x" | ForEach-Object { [int]$_ }
$frames = (Get-Item $Reference).Length / ($w * $h * 3)
$raw = "build\psnr_decoded.rgb"
& ffmpeg -y -v error -f mjpeg -i $Decoded -pix_fmt rgb24 -f rawvideo $raw
if ((Get-Item $raw).Length -ne $frames * $w * $h * 3) {
    throw "liczba zdekodowanych klatek rozni sie od referencji"
}
$log = & ffmpeg -hide_banner -nostats -f rawvideo -pixel_format rgb24 -video_size $Size -framerate $Fps -i $raw -f rawvideo -pixel_format rgb24 -video_size $Size -framerate $Fps -i $Reference -filter_complex "[0:v][1:v]psnr" -f null - 2>&1 | Out-String
if ($log -match "average:(\S+)") {
    $Matches[1]
} else {
    throw "brak wyniku PSNR`n$log"
}