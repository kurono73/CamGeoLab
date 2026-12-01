param([string]$Blender = 'blender')
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskSource = Join-Path $taskRoot 'camgeolab'
$taskDist = Join-Path $taskRoot 'dist'
New-Item -ItemType Directory -Force $taskDist | Out-Null
& $Blender --factory-startup --command extension build --source-dir $taskSource --output-dir $taskDist
if ($LASTEXITCODE -ne 0) { throw 'Extension build failed' }
$taskPackage = Join-Path $taskDist 'camgeolab-0.8.0.zip'
& $Blender --factory-startup --command extension validate $taskPackage
if ($LASTEXITCODE -ne 0) { throw 'Extension validation failed' }
