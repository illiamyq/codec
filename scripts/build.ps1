param([string]$Config = "Release")
Set-Location (Split-Path $PSScriptRoot -Parent)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build build --config $Config
exit $LASTEXITCODE
