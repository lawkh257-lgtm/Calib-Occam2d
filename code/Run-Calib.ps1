param(
    [ValidateSet('Verify', 'Predict', 'Test', 'Integrity')]
    [string]$Mode = 'Verify',
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
Push-Location $PSScriptRoot
try {
    if ($Mode -eq 'Integrity') {
        foreach ($line in Get-Content -LiteralPath 'CHECKSUMS.sha256' -Encoding UTF8) {
            if (-not $line.Trim()) { continue }
            $parts = $line -split '  ', 2
            $actual = (Get-FileHash -LiteralPath $parts[1] -Algorithm SHA256).Hash
            if ($actual -ne $parts[0]) { throw "Checksum mismatch: $($parts[1])" }
        }
        Write-Host 'All packaged file checksums passed.'
        return
    }
    if (-not $Python) {
        $localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $localPython) { $Python = $localPython }
        else { $Python = 'python' }
    }
    switch ($Mode) {
        'Verify' { & $Python 'verify_demo.py' }
        'Test' { & $Python '-m' 'unittest' 'tests.test_calib_timeorder' }
        'Predict' {
            $output = Join-Path 'outputs' ('prediction_' + [DateTime]::Now.ToString('yyyyMMdd_HHmmss_fff'))
            & $Python 'predict_timelapse_npz.py' '--ckpt' 'weights/calib_change_fieldshape_refine_v2.pt' '--npz' 'data/demo/weak_sample_0001.npz' '--out-dir' $output '--no-decision'
        }
    }
    if ($LASTEXITCODE -ne 0) { throw "Calib $Mode failed: exit $LASTEXITCODE" }
} finally {
    Pop-Location
}
