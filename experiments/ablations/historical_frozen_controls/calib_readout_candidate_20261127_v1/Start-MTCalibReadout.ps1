param(
    [string]$Manifest = 'D:\Occam_datasets\mt_mixed_review_v2_20261125\manifest.json',
    [string]$ParentRoot = 'D:\Occam\runs_revision_v2\mixed_huber_mse_v3',
    [string]$FeatureOutput = 'D:\Occam\runs_revision_v6\calib_conditioned_gain_v1',
    [string]$ReadoutOutput = 'D:\Occam\runs_revision_v6\calib_readout_v1',
    [int[]]$Seeds = @(42, 123, 2024)
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Test-Path -LiteralPath $Manifest)) { throw "Manifest not found: $Manifest" }
Push-Location -LiteralPath $here
try {
    foreach ($seed in $Seeds) {
        $featureRun = Join-Path $FeatureOutput ("calib_context_s{0}" -f $seed)
        $readoutRun = Join-Path $ReadoutOutput ("calib_context_s{0}" -f $seed)
        $comparison = Join-Path $readoutRun 'comparison.json'
        if (Test-Path -LiteralPath $comparison) {
            if (-not (Test-Path -LiteralPath (Join-Path $readoutRun 'fitted.pt.index.json'))) {
                throw "Readout comparison exists but fitted weight index is missing: $readoutRun"
            }
            $audit = Get-Content -LiteralPath (Join-Path $readoutRun 'run.json') -Raw | ConvertFrom-Json
            if ($audit.seed -ne $seed -or $audit.manifest_sha256 -ne (Get-FileHash -LiteralPath $Manifest -Algorithm SHA256).Hash.ToLowerInvariant()) {
                throw "Existing readout seed/manifest differs: $readoutRun"
            }
            if ($audit.readout_fit.script_sha256 -ne (Get-FileHash -LiteralPath (Join-Path $here 'fit_calib_readout.py') -Algorithm SHA256).Hash.ToLowerInvariant()) {
                throw "Existing readout fitting source differs: $readoutRun"
            }
            $index = Get-Content -LiteralPath (Join-Path $readoutRun 'fitted.pt.index.json') -Raw | ConvertFrom-Json
            $weight = Join-Path $readoutRun $index.file
            if ($index.sha256 -ne (Get-FileHash -LiteralPath $weight -Algorithm SHA256).Hash.ToLowerInvariant()) {
                throw "Existing readout weight checksum mismatch: $weight"
            }
            $report = Get-Content -LiteralPath $comparison -Raw | ConvertFrom-Json
            Write-Host "[SKIP EXISTING READOUT] seed=$seed; fixed-threshold accepted=$($report.accepted)"
            continue
        }
        $lastEpoch = 0
        $history = Join-Path $featureRun 'history.csv'
        if (Test-Path -LiteralPath $history) {
            $records = @(Import-Csv -LiteralPath $history)
            if ($records.Count -gt 0) { $lastEpoch = [int]$records[-1].epoch }
        }
        $finished = Test-Path -LiteralPath (Join-Path $featureRun 'completed.json')
        if ($lastEpoch -lt 24 -and -not $finished) {
            $remaining = 24 - $lastEpoch
            $arguments = @('-3', '-m', 'calib_conditioned_gain.cli', 'train', '--manifest', $Manifest,
                '--backbone', (Join-Path $ParentRoot ("calib_no_cal_huber_s{0}\best.pt" -f $seed)),
                '--calibrator', (Join-Path $ParentRoot ("calib_only_huber_s{0}\best.pt" -f $seed)),
                '--output', $featureRun, '--seed', "$seed", '--epochs', '80', '--patience', '20',
                '--batch-size', '16', '--lr', '0.0003', '--device', 'cuda', '--stop-after', "$remaining")
            if (Test-Path -LiteralPath (Join-Path $featureRun 'last.pt.index.json')) { $arguments += '--resume' }
            Write-Host "[NEW ADAPTER ONLY] seed=$seed; maximum feature epoch=24"
            & py @arguments
            if ($LASTEXITCODE -ne 0) { throw "Feature adaptation failed: $featureRun" }
        }
        Write-Host "[ONE TRAIN-ONLY CONSTRAINED READOUT] seed=$seed"
        & py -3 (Join-Path $here 'fit_calib_readout.py') --manifest $Manifest `
            --checkpoint (Join-Path $featureRun 'best_unconstrained.pt') --output $readoutRun --device cuda
        if ($LASTEXITCODE -ne 0) { throw "Readout fitting failed: $readoutRun" }
        $report = Get-Content -LiteralPath $comparison -Raw | ConvertFrom-Json
        if (-not $report.accepted) {
            Write-Warning "seed=$seed did not pass all fixed-threshold guards. fitted.pt is a candidate; best.pt retains the parent. Do not call this an accepted improvement."
        }
    }
    Write-Host 'Requested new-adapter/readout replications finished. Old networks were not retrained. No test evaluation was started.'
}
finally { Pop-Location }
