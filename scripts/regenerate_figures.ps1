<#
.SYNOPSIS
    Regenerate the WUI instrument-paper (ES&T Air, v6) figures and tables.

.DESCRIPTION
    Runs the figure scripts in dependency order with the project conda
    environment. Machine-specific paths come from data_config.json in the repo
    root; nothing here is machine-specific. Output files carry today's ISO date,
    so a run on a new day writes new files. Without -Overwrite, a script that
    finds today's files already present stops with FileExistsError and the
    batch moves on to the next script.

    Order matters:
      1. aerotrak_coincidence writes the per-burn coincidence CSV that the
         SMPS crosscheck, the coincidence fit, the MODULAIR scripts,
         spatial_variation_analysis, and bracketing read.
      2. modulair_5sec_peak_window writes the saturation and QA/QC tables
         that bracketing reads.
      3. spatial_variation_analysis writes the workbook that
         spatial_variation_analysis_plot reads.

.PARAMETER Overwrite
    Pass --overwrite to every script that accepts it, replacing files that
    already carry today's date.

.PARAMETER EnvName
    Conda environment to run in (default: wui, from environment.yaml).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\regenerate_figures.ps1

.NOTES
    Author: Nathan Lima
    Created: 2026-12-27
    Update log:
        2026-12-27: Initial version.
        2026-12-27: TOC step now runs toc_visual_abstract.py (this paper);
            toc_figure_script.py makes the companion paper's TOC and is not run.
    Windows PowerShell 5.1 compatible.
#>
param(
    [switch]$Overwrite,
    [string]$EnvName = "wui"
)

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

# Python prints units such as µg/m³ and cm⁻³; force UTF-8 so a cp1252 console
# does not raise UnicodeEncodeError. Agg keeps any plt.show() from opening
# windows; unbuffered output keeps the console current while piped.
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:MPLBACKEND = "Agg"

$stamp = Get-Date -Format "yyyy-MM-dd_HHmm"
$log = Join-Path $env:TEMP "wui_regenerate_figures_$stamp.log"
Start-Transcript -Path $log | Out-Null

Write-Host "Machine: $env:COMPUTERNAME"
Write-Host "Repo:    $repo"

if (-not (Test-Path (Join-Path $repo "data_config.json"))) {
    Write-Host "data_config.json not found in $repo. Copy data_config.template.json and set the paths for this machine." -ForegroundColor Red
    Stop-Transcript | Out-Null
    exit 1
}

# Resolve the environment's python once, so no conda activation hook is needed.
$py = (& conda run -n $EnvName python -c "import sys; print(sys.executable)") | Select-Object -Last 1
if (-not $py -or -not (Test-Path $py)) {
    Write-Host "Could not find python in conda environment '$EnvName'. Check 'conda env list'." -ForegroundColor Red
    Stop-Transcript | Out-Null
    exit 1
}
Write-Host "Python:  $py"

# Check data_config.json for every key the scripts below read, before any long run.
$check = @'
import json
from pathlib import Path
cfg = json.loads(Path('data_config.json').read_text(encoding='utf-8'))
need_common = ['burn_log', 'burn_calcs', 'output_figures', 'peak_concentrations',
               'spatial_variation', 'coincidence_analysis', 'coincidence_figures',
               'quantaq_analysis', 'quantaq_figures', 'bracketing_analysis',
               'bracketing_figures', 'kcl_cadr_smps']
need_inst = ['aerotrak_bedroom', 'aerotrak_kitchen', 'dusttrak', 'miniams',
             'purpleair', 'quantaq_bedroom', 'quantaq_kitchen', 'smps']
miss = [k for k in need_common if k not in cfg.get('common_folders', {})]
miss += [k for k in need_inst if k not in cfg.get('instruments', {})]
if miss:
    raise SystemExit('data_config.json is missing: ' + ', '.join(miss)
                     + '. Copy them from data_config.template.json.')
print('data_config.json has every key the figure scripts read.')
'@
$checkFile = Join-Path $env:TEMP "wui_check_config_$stamp.py"
Set-Content -Path $checkFile -Value $check -Encoding UTF8
& $py $checkFile | Out-Host
$checkCode = $LASTEXITCODE
Remove-Item $checkFile -ErrorAction SilentlyContinue
if ($checkCode -ne 0) {
    Stop-Transcript | Out-Null
    exit 1
}

# Script, accepts --overwrite, what it makes.
$steps = @(
    @{ Script = "src/aerotrak_coincidence.py";             Flag = $true;  Note = "3.2.2 AeroTrak coincidence (per-burn CSV, overlay)" },
    @{ Script = "src/smps_reversal_crosscheck.py";         Flag = $false; Note = "3.2.2 SMPS crosscheck grid" },
    @{ Script = "src/aerotrak_smps_coincidence_fit.py";    Flag = $true;  Note = "3.2.2 Figure 3 panels and SI per-record figure" },
    @{ Script = "src/modulair_5sec_peak_window.py";        Flag = $true;  Note = "3.2.3 MODULAIR saturation and QA/QC" },
    @{ Script = "src/modulair_5sec_post_peak.py";          Flag = $true;  Note = "3.2.3 MODULAIR post-peak" },
    @{ Script = "src/bracketing.py";                       Flag = $true;  Note = "3.2.4 DustTrak upper bound" },
    @{ Script = "src/peak_concentration_script.py";        Flag = $true;  Note = "Figure 2 Burn 9 PM2.5 comparison" },
    @{ Script = "src/spatial_variation_analysis.py";       Flag = $false; Note = "3.3 spatial variation workbook" },
    @{ Script = "src/spatial_variation_analysis_plot.py";  Flag = $true;  Note = "3.3 arrival lag and R_sub" },
    @{ Script = "src/decay_window_sensitivity.py";         Flag = $true;  Note = "SI decay-window sensitivity" },
    @{ Script = "src/smps_heatmap.py";                     Flag = $false; Note = "SI SMPS heatmaps, Burn 10" },
    @{ Script = "src/smps_size_distribution_comparison.py"; Flag = $false; Note = "SI SMPS size distributions" },
    @{ Script = "src/toc_visual_abstract.py";              Flag = $true;  Note = "Visual abstract (TOC graphic)" }
)

$results = @()
foreach ($s in $steps) {
    $argList = @($s.Script)
    if ($Overwrite -and $s.Flag) { $argList += "--overwrite" }
    Write-Host ""
    Write-Host ("=" * 78)
    Write-Host ("{0}  ({1})" -f $s.Script, $s.Note) -ForegroundColor Cyan
    Write-Host ("=" * 78)
    $t0 = Get-Date
    & $py @argList | Out-Host
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $results += [pscustomobject]@{ Script = $s.Script; ExitCode = $code; Minutes = $mins }
}

Write-Host ""
Write-Host "Summary (exit code 0 = finished):"
$results | Format-Table -AutoSize | Out-Host
$failed = @($results | Where-Object { $_.ExitCode -ne 0 })
if ($failed.Count -gt 0) {
    Write-Host ("{0} script(s) failed. If the error is FileExistsError, today's files already exist: rerun with -Overwrite." -f $failed.Count) -ForegroundColor Yellow
}
Write-Host "Log: $log"
Stop-Transcript | Out-Null
