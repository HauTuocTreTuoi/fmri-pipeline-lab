$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$root = Join-Path $PSScriptRoot '.runtime'
$env:UV_UNMANAGED_INSTALL = Join-Path $root 'uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
$env:UV_CACHE_DIR = Join-Path $root 'cache'
$env:UV_NO_MODIFY_PATH = '1'
$env:PYTHONUTF8='1'
$uv = Join-Path $env:UV_UNMANAGED_INSTALL 'uv.exe'
$venv = Join-Path $root 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
$flag = Join-Path $root 'ready'
$req = Join-Path $PSScriptRoot 'requirements.txt'
$key = (Get-FileHash -LiteralPath $req).Hash
if (!(Test-Path -LiteralPath $py) -or !(Test-Path -LiteralPath $flag) -or (Get-Content -LiteralPath $flag -Raw).Trim() -ne $key) {
  Write-Host "Preparing a private environment. The first setup downloads Python and the scientific libraries."
  $null=New-Item -Force -ItemType Directory -Path $root
  if (!(Test-Path -LiteralPath $uv)) {
    $installer=Join-Path $root 'uv-install.ps1'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://astral.sh/uv/install.ps1' -OutFile $installer
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer
    if (!(Test-Path -LiteralPath $uv)) {throw 'Unable to install uv. Check the network or use the offline runtime.'}
  }
  if (!(Test-Path -LiteralPath $py)) {
    & $uv venv --python 3.12 $venv
    if ($LASTEXITCODE -ne 0) {throw 'Python setup failed.'}
  }
  & $uv pip install --python $py -r $req
  if ($LASTEXITCODE -ne 0) {throw 'Could not install the required packages.'}
  Set-Content -LiteralPath $flag -Value $key
}
& $py -s (Join-Path $PSScriptRoot 'app.py')
exit $LASTEXITCODE
