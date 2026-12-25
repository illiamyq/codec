param([string[]]$Warianty = @("krok-openmp", "v4-gpu-podstawy", "v5-gpu-potok", "v6-gpu-dct-shared"))
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root

function Build([string]$src, [string]$dst, [string[]]$opts) {
    cmake -S $src -B $dst -G "Visual Studio 17 2022" -A x64 @opts | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "cmake: $src" }
    cmake --build $dst --config Release --target mycodec --parallel | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "build: $src" }
}

Build "." "build" @()
Build "." "build-prof" @("-DMYCODEC_NVTX=ON")
foreach ($tag in $Warianty) {
    $dir = "build-warianty\$tag"
    if (-not (Test-Path "$dir\src\CMakeLists.txt")) {
        New-Item -ItemType Directory -Force "$dir\src" | Out-Null
        git archive --format=tar -o "$dir\src.tar" $tag
        if ($LASTEXITCODE -ne 0) { throw "git archive: $tag" }
        tar -xf "$dir\src.tar" -C "$dir\src"
        if ($LASTEXITCODE -ne 0) { throw "tar: $tag" }
    }
    Build "$dir\src" "$dir\build" @()
}
Get-ChildItem build\Release\mycodec.exe, build-prof\Release\mycodec.exe, build-warianty\*\build\Release\mycodec.exe | Select-Object FullName, LastWriteTime
