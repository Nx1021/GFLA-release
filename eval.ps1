param(
    [ValidateSet("kinect", "realsense")]
    [string]$Camera = "kinect",

    [string]$DumpFolder = "",

    [int]$Workers = 3,

    [int]$SceneStart = 100,

    [int]$SceneEnd = 190,

    [int]$TopK = 50,

    [string]$PythonExe = "",

    [switch]$Polling,

    [switch]$NoAnalyze
)

$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $DefaultPython = "D:\Anaconda\envs\LPCG\python.exe"
    if (Test-Path -LiteralPath $DefaultPython) {
        $PythonExe = $DefaultPython
    }
    else {
        $PythonExe = "python"
    }
}

if ([string]::IsNullOrWhiteSpace($DumpFolder)) {
    if ($Camera -eq "kinect") {
        $DumpFolder = "logs\test_outputs\kinect_best\results"
    }
    else {
        $DumpFolder = "logs\test_outputs\realsense_best\results"
    }
}

if ([System.IO.Path]::IsPathRooted($DumpFolder)) {
    $DumpFolderFull = [System.IO.Path]::GetFullPath($DumpFolder)
}
else {
    $DumpFolderFull = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $DumpFolder))
}

if (-not (Test-Path -LiteralPath $DumpFolderFull)) {
    throw "Dump folder does not exist: $DumpFolderFull. Run test.py first."
}

if ((Split-Path -Leaf $DumpFolderFull) -eq "GPCDataset_Grasp1B") {
    Write-Host "Leaf folder is GPCDataset_Grasp1B; using its parent as eval dump folder."
    $DumpFolderFull = Split-Path -Parent $DumpFolderFull
}

Write-Host "Eval workers: $Workers"
Write-Host "Camera: $Camera"
Write-Host "Scenes: [$SceneStart, $SceneEnd)"
Write-Host "Dump folder: $DumpFolderFull"
Write-Host "Python: $PythonExe"
if ($Polling -and -not $NoAnalyze) {
    Write-Host "Polling mode is enabled; automatic analysis will be skipped because workers keep waiting for new results."
}

Get-ChildItem -LiteralPath $DumpFolderFull -Recurse -Filter *.lock -File -ErrorAction SilentlyContinue | ForEach-Object {
    Write-Host "Deleting stale lock:" $_.FullName
    Remove-Item -LiteralPath $_.FullName -Force
}

$Processes = @()
for ($i = 0; $i -lt $Workers; $i++) {
    $ArgsList = @(
        "eval.py",
        "--dataset", "grasp1b",
        "--camera", $Camera,
        "--dump-folder", "`"$DumpFolderFull`"",
        "--scene-start", "$SceneStart",
        "--scene-end", "$SceneEnd",
        "--top-k", "$TopK"
    )

    if ($Polling) {
        $ArgsList += "--polling"
    }

    Write-Host "Starting eval.py worker #$($i + 1)"
    $Processes += Start-Process -FilePath $PythonExe -ArgumentList ($ArgsList -join " ") -WorkingDirectory $ProjectRoot -PassThru
    Start-Sleep -Milliseconds 1500
}

if (-not $Polling) {
    foreach ($Process in $Processes) {
        Wait-Process -Id $Process.Id
    }

    if (-not $NoAnalyze) {
        Write-Host "All eval workers finished. Running eval_analyze.py..."
        $EvalResultDir = Join-Path $DumpFolderFull "eval_result"
        $AnalyzeArgs = @(
            "eval_analyze.py",
            "--camera", $Camera,
            "--eval-result-dir", "`"$EvalResultDir`"",
            "--top-k", "$TopK"
        )
        & $PythonExe @AnalyzeArgs
    }
}