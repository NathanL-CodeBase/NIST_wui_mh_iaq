# Manufactured Housing Wildland-Urban Interface (WUI) Fire Smoke Study

Repository for NIST WUI manufactured home indoor air quality (IAQ) study Python tools. Includes scripts for particulate matter concentration analysis, Clean Air Delivery Rate (CADR) calculations, spatial variation quantification, instrument validation, and statistical modeling of wildfire smoke infiltration events in a manufactured home test structure.

## Project Overview

This project analyzes indoor air quality during simulated wildfire smoke infiltration events in the NIST [Indoor Air Quality (IAQ) Test House](https://www.nist.gov/laboratories/tools-instruments/indoor-air-quality-test-house). The research investigates the effectiveness of various mitigation strategies for protecting indoor environments from wildfire smoke:

- Particulate matter (PM) concentration dynamics during smoke infiltration events
- Clean Air Delivery Rate (CADR) calculations for air cleaning devices
- Spatial variation in PM concentrations across different rooms
- Particle size distribution analysis (0.3 μm to 25 μm)
- Decay rate characterization for different mitigation strategies
- Filter performance evaluation (MERV 12A and MERV 13)
- Compartmentalization strategy comparison

## Disclaimer

Certain commercial equipment, instruments, software, or materials are identified in this repository in order to specify the experimental and analytical procedures adequately. Such identification is not intended to imply recommendation or endorsement of any product or service by NIST, nor is it intended to imply that the materials or equipment identified are necessarily the best available for the purpose.

## Repository Structure

```
NIST_wui_mh_iaq/
├── .vscode/                          # VS Code configuration
│   └── settings.json
├── .gitignore
├── CODEMETA.yaml                     # NIST Software Portal metadata
├── CODEOWNERS                        # Repository ownership for PR reviews
├── LICENSE.md                        # NIST software licensing statement
├── README.md
├── data_config.json                  # Active configuration (gitignored)
├── data_config.template.json         # Configuration template
├── wui.yml                           # Conda environment specification
├── pdf_links.md                     # Public download links for instrument manuals and data sheets
│
├── src/                              # Core analysis scripts
│   ├── __init__.py                   # Package initialization
│   ├── data_paths.py                 # Portable data access via data_config.json
│   ├── fig_style.py                  # Shared ES&T Air figure styling (Section 3.2)
│   │
│   │ # CADR (Clean Air Delivery Rate) Analysis
│   ├── clean_air_delivery_rates_update.py
│   ├── clean_air_delivery_rates_barchart.py
│   ├── clean_air_delivery_rates_pmsizes.py
│   ├── clean_air_delivery_rates_pmsizes_SIUniformaty.py
│   ├── clean_air_delivery_rates_vs_total_surface_area.py
│   ├── cadr_comparison_statistical_analysis.py
│   │
│   │ # Compartmentalization & Mitigation Strategy Analysis
│   ├── compartmentalization_strategy_comparison.py
│   ├── decay_rate_barchart.py
│   ├── decay_window_sensitivity.py
│   │
│   │ # Concentration Dynamics
│   ├── conc_increase_to_decrease.py
│   ├── peak_concentration_script.py
│   ├── bracketing.py
│   ├── co2_decay_comparison.py
│   │
│   │ # Instrument Behavior Characterization
│   ├── aerotrak_coincidence.py
│   ├── aerotrak_smps_coincidence_fit.py
│   ├── modulair_5sec_io.py
│   ├── modulair_5sec_peak_window.py
│   ├── modulair_5sec_post_peak.py
│   │
│   │ # Spatial Variation Analysis
│   ├── spatial_variation_analysis.py
│   ├── spatial_variation_analysis_plot.py
│   ├── spatial_variation_analysis_plot_timeseries.py
│   │
│   │ # Instrument Comparison & Validation
│   ├── dusttrak-rh_comparison.py
│   ├── purpleair_comparison.py
│   ├── quantaq_pm2.5_burn8.py
│   ├── general_particle_count_comparison.py
│   ├── aham_ac1_comparison.py
│   ├── temp-rh_comparison.py
│   │
│   │ # SMPS (Scanning Mobility Particle Sizer) Analysis
│   ├── smps_filterperformance.py
│   ├── smps_finepm_comparison.py
│   ├── smps_heatmap.py
│   ├── smps_mass_vs_conc.py
│   ├── smps_size_bin_barchart.py
│   ├── smps_size_distribution_comparison.py
│   ├── smps_decay_report.py
│   ├── smps_reversal_crosscheck.py
│   ├── smps_units.py
│   │
│   │ # Data Processing & Utilities
│   ├── remove_aerotrak_dup_data.py
│   ├── mh_relay_control_log.py
│   ├── toc_figure_script.py          # Companion-paper TOC figure (published)
│   ├── toc_visual_abstract.py        # Instrument-paper visual abstract (TOC graphic)
│   │
│   │ # Data Release (MIDAS)
│   └── data_release/                 # Builds the public tidy-CSV PM data release
│       ├── __init__.py
│       ├── build_release.py          # Orchestrator: run exporters, write CSVs + manifest
│       ├── release_config.py         # Instrument registry (single source of truth)
│       ├── exporters.py              # Per-instrument tidy-schema exporters
│       ├── burns.py                  # Burn-date bookkeeping and per-row burn tagging
│       ├── writers.py                # Standard-column CSV writer (no silent overwrite)
│       └── readme.py                 # README_dataset.md generator
│
├── scripts/                          # Reusable utility modules
│   ├── __init__.py
│   ├── datetime_utils.py             # DateTime handling and time synchronization
│   ├── data_filters.py               # Data filtering and quality control
│   ├── statistical_utils.py          # Curve fitting and statistical analysis
│   ├── plotting_utils.py             # Standardized Bokeh figure creation
│   ├── instrument_config.py          # Instrument configs and bin definitions
│   ├── data_loaders.py               # Instrument-specific data loading
│   ├── spatial_analysis_utils.py     # Spatial variability calculations
│   ├── metadata_utils.py             # Script metadata and provenance strings
│   ├── export_smps_total_concentration.py
│   ├── test_utilities.py             # Utility module tests
│   └── README.md                     # Detailed module documentation
│
└── testing/                          # Diagnostic and testing scripts
    ├── diagnostic_hourly_ratios.py
    ├── diagnostic_spatial_variation.py
    ├── diagnostic_timestamp_alignment.py
    └── quantaq_5sec_timeseries.py
```

## Experimental Design

The study conducted multiple controlled burn experiments (Burn 1–10) in a manufactured home test structure with the following instrumentation:

**Monitoring Instruments:**
- **TSI AeroTrak 9306-V2**: Handheld optical particle counters (six channels, 0.3–25 µm) in Bedroom 2 and the kitchen/morning room
- **QuantAQ MODULAIR-PM**: Low-cost PM sensors in multiple locations
- **TSI DustTrak DRX 8533**: Real-time aerosol monitor
- **TSI SMPS (Classifier 3080, long DMA 3081, butanol CPC 3772)**: Mobility size distribution, 64 channels per decade (9–437 nm)
- **PurpleAir Classic PA-II**: Community-grade PM sensors
- **Vaisala**: Temperature and relative humidity sensors
- **Aranet4**: CO₂ sensors in Bedroom, Entry, and MH Outside locations

**Measured Pollutants:**
- PM₀.₅, PM₁, PM₂.₅, PM₃, PM₄, PM₅, PM₁₀, PM₁₅, PM₂₅ (μg/m³)
- Particle number concentrations (#/cm³)
- Particle size distributions

**Mitigation Strategies Tested:**
- Portable air cleaners with MERV filtration (various CADR ratings)
- Central HVAC systems with MERV 12A and MERV 13 filters
- Room compartmentalization (closed bedroom with/without filtration)
- Multiple filter configurations (1 and 2 filters analyzed; 4-filter configuration excluded due to data quality issues)

## Installation

### Prerequisites

- Python 3.13+
- Conda (recommended for environment management)

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/usnistgov/WUI_MH_IAQ.git
   cd WUI_MH_IAQ
   ```

2. Create the conda environment:
   ```bash
   conda env create -f wui.yml
   conda activate wui
   ```

3. Configure data paths:
   ```bash
   cp data_config.template.json data_config.json
   ```
   Edit `data_config.json` to set the correct `data_root` path for your machine:
   ```json
   {
     "machine_name": "YourMachineName",
     "data_root": "C:/path/to/your/WUI_smoke",
     "instruments": { ... }
   }
   ```
   See `data_config.template.json` for the complete structure with all instruments.

4. Verify configuration:
   ```bash
   python -c "from src.data_paths import resolver; resolver.list_instruments()"
   ```

**Note:** `data_config.json` is excluded from version control (`.gitignore`). Each user maintains their own local configuration.

## Usage

### Running Analysis Scripts

Scripts in `src/` can be run from the command line or interactively in Jupyter/VS Code:

```bash
# Run CADR analysis
python src/clean_air_delivery_rates_update.py

# Run spatial variation analysis
python src/spatial_variation_analysis.py
python src/spatial_variation_analysis_plot.py
```

### Regenerating the instrument-paper figures

With the `wui` conda environment active and this machine's `data_config.json` in place:

```powershell
conda activate wui; python scripts\regenerate_figures.py
```

The script checks `data_config.json` for every key the figure scripts read, then runs them in dependency order and prints a pass/fail summary with a log in the system temp folder. Outputs carry today's date; add `--overwrite` to replace files already written today, `--only STEP ...` to run selected steps, or `--list` to see the steps.

### Data Structure

Ensure your data files are organized as follows:

```
WUI_smoke/
├── burn_log.xlsx
├── burn_data/
│   ├── aerotraks/
│   │   ├── bedroom2/
│   │   │   └── all_data.xlsx
│   │   └── kitchen/
│   │       └── all_data.xlsx
│   ├── quantaq/
│   │   ├── MOD-PM-00194-*.csv        # QuantAQ bedroom
│   │   └── MOD-PM-00197-*.csv        # QuantAQ kitchen
│   ├── dusttrak/
│   │   └── *.xlsx
│   ├── smps/
│   │   └── *.txt
│   ├── purpleair/
│   │   └── *.csv
│   ├── miniams/
│   │   └── *.csv
│   ├── vaisala_th/
│   │   └── *.xlsx
│   ├── co2/
│   │   └── *.csv
│   └── relaycontrol/
│       └── *.txt
├── burn_dates_decay_aerotraks_bedroom.xlsx
├── burn_dates_decay_aerotraks_kitchen.xlsx
├── burn_dates_decay_smps.xlsx
├── peak_concentrations_all_instruments.xlsx
├── spatial_variation_analysis.xlsx
└── Paper_figures/                    # Output directory for plots
```

### Analysis Scripts Overview

#### CADR (Clean Air Delivery Rate) Analysis
- **`clean_air_delivery_rates_update.py`**: Primary CADR calculation with exponential decay fitting for all instruments
- **`clean_air_delivery_rates_barchart.py`**: CADR visualization across burn experiments
- **`clean_air_delivery_rates_pmsizes.py`**: Size-resolved CADR and exponential decay fitting across all instruments (AeroTrak, DustTrak, QuantAQ, SMPS, MiniAMS, PurpleAir); exports decay rates and 95% confidence intervals to Excel for downstream barchart scripts
- **`clean_air_delivery_rates_pmsizes_SIUniformaty.py`**: CADR analysis with SI unit formatting and uniformity checks
- **`clean_air_delivery_rates_vs_total_surface_area.py`**: CADR vs. particle surface area correlation
- **`cadr_comparison_statistical_analysis.py`**: Statistical comparison of CADR values across experimental conditions

#### Compartmentalization and Mitigation Strategy Analysis
- **`compartmentalization_strategy_comparison.py`**: Comparison of compartmentalization approaches (open house vs. closed bedroom vs. closed bedroom with filtration)
- **`decay_rate_barchart.py`**: Decay rate visualization and comparison
- **`decay_window_sensitivity.py`**: Refits the published Morning Room decay rates (Burns 06 to 10) over one common window, the intersection of each instrument's published fit window, and reports the per-instrument change and the max/min spread in k. Reads `<instrument>_decay_and_CADR_edited.xlsx` and writes ISO-dated CSV, Markdown, and PDF/PNG outputs to `burn_calcs/decay_window_sensitivity/`; the published decay files are left unchanged

#### Concentration Dynamics
- **`conc_increase_to_decrease.py`**: Analysis of concentration increase vs. decay phase
- **`peak_concentration_script.py`**: Peak PM concentration identification and characterization
- **`bracketing.py`**: Upper bound on the true peak PM mass concentration from the DustTrak photometer divided by biomass-smoke correction factors (1.6 to 4), with the co-located AeroTrak, MODULAIR-PM, and PurpleAir peaks reported as readings, not bounds; no lower bound is set because no instrument has a known bias direction at the peak
- **`co2_decay_comparison.py`**: Plots CO₂ traces (Bedroom, Entry, MH Outside) and fits exponential decay to bedroom CO₂ over user-defined intervals to quantify decay rates with uncertainty

#### Instrument Behavior Characterization
- **`aerotrak_coincidence.py`**: Validates the transient optical-coincidence claim: detects bin reversals in the AeroTrak channels, estimates coincidence losses via a Poisson dead-time model on the total count of all channels (the TSI limit is instrument-wide) under both readings of the spec (210 cm⁻³ as the true or the reported concentration), checks counts conservation, and cross-checks against co-located SMPS number concentration
- **`aerotrak_smps_coincidence_fit.py`**: Tests the coincidence model against the SMPS without using the spec: scales the SMPS 300–437 nm band to the AeroTrak1 total at low concentration, fits the sensing volume to the reported-versus-true curve, and reports its sensitivity (scale-factor quartiles, leave-one-burn-out); also the share of PM3 mass in the 1.0–3.0 µm channel during the 0.3–0.5 µm collapse, the SMPS-to-AeroTrak ratio outside and during overload, and whether the SMPS volume distribution can anchor PM2.5. Writes the main-text Figure 3 panels and the SI per-record figure. Run after `aerotrak_coincidence.py`
- **`modulair_5sec_io.py`**: Shared I/O for the MODULAIR-PM analyses: loads the raw on-instrument 5 s SD-card record (no QA/QC) and the QA/QC-filtered 1-minute portal product, with UTC-to-local and per-unit clock-correction handling
- **`modulair_5sec_peak_window.py`**: Characterizes the raw 5 s MODULAIR-PM record around the smoke peak: the span with the PMS5003 nephelometer at the 16-bit ceiling (65535), OPC-N3 bin 0 suppression, and how both line up with the portal QA/QC removal interval. Writes the Burn 06 QA/QC time series and the OPC-N3 time-series grid (main text), plus a per-record saturation and QA/QC table (SI). Run before `modulair_5sec_post_peak.py`
- **`modulair_5sec_post_peak.py`**: Quantifies the post-peak OPC-N3 small-bin count inversion, measured from garage-door closure (t_ref). Reports portal PM2.5 over co-located AeroTrak PM3 at t_ref + 0.5 h and + 2 h, and Bedroom 2 OPC-N3 bin 0 over SMPS 300-437 nm number concentration at t_ref + 2 h; writes two SI figures

#### Spatial Variation Analysis
- **`spatial_variation_analysis.py`**: Spatial variability quantification (Peak Ratio Index, Average Ratio, RSD)
- **`spatial_variation_analysis_plot.py`**: Interactive Bokeh visualizations comparing bedroom vs. morning room
- **`spatial_variation_analysis_plot_timeseries.py`**: Time-series spatial analysis plots

#### Instrument Comparison and Validation
- **`dusttrak-rh_comparison.py`**: DustTrak performance and relative humidity effects
- **`purpleair_comparison.py`**: PurpleAir sensor validation against reference instruments
- **`quantaq_pm2.5_burn8.py`**: QuantAQ sensor analysis for specific burn experiment
- **`general_particle_count_comparison.py`**: Cross-instrument particle count comparison
- **`aham_ac1_comparison.py`**: AHAM AC-1 smoke concentration standard comparison with WUI measurements
- **`temp-rh_comparison.py`**: Temperature and relative humidity correlation with PM measurements

#### SMPS (Scanning Mobility Particle Sizer) Analysis
- **`smps_filterperformance.py`**: Filter performance evaluation using ultrafine particle measurements
- **`smps_finepm_comparison.py`**: Fine PM behavior comparison across instruments
- **`smps_heatmap.py`**: Particle size distribution evolution heatmap
- **`smps_mass_vs_conc.py`**: Mass concentration vs. number concentration analysis
- **`smps_size_bin_barchart.py`**: CADR-per-CR-box barcharts grouped by SMPS size bins (9–100 nm, 100–200 nm, 200–300 nm, 300–437 nm) for filter count, new vs. used filter, and MERV grade comparisons
- **`smps_size_distribution_comparison.py`**: Compares normalized dN/dlogDp distributions of WUI mixed-fuel smoke against the KCl challenge aerosol used for ASTM CADR derivation
- **`smps_decay_report.py`**: Extracts the four coarse-band SMPS decay rates for Burn 01 (the no-filtration whole-house baseline) from the fitted `SMPS_decay_and_CADR.xlsx`, converts each first-order rate to a half-life (ln(2)/k, minutes), and writes a compact CSV for the Section 3.4 natural-decay analysis; performs no fitting itself
- **`smps_reversal_crosscheck.py`**: Cross-checks the AeroTrak Ch1 (0.3–0.5 μm) coincidence-overload claim against the SMPS, an independent non-optical (electrical-mobility) reference; for each Bedroom 2 reversal window it compares the reported Ch1 count, the SMPS 300–437 nm number concentration, and the Poisson prediction of the true total concentration from the AeroTrak total count at the Ch1 trough
- **`smps_units.py`**: The TSI AIM exports hold per-channel concentration ("Units: Concentration (DW)"); converts to dN/dlogDp or dM/dlogDp by the channels per decade (64). Band sums and the geometric mean diameter need no conversion

#### Data Processing Utilities
- **`data_paths.py`**: Portable path resolver; reads `data_config.json` to provide machine-independent access to instrument data folders and common files without hardcoded paths
- **`fig_style.py`**: Shared ES&T Air figure styling for the Section 3.2 instrument figures: single source of truth for matplotlib settings, column widths (single, 1.5, and double), and the colorblind-safe Okabe-Ito categorical palette used by the bracketing, MODULAIR-PM peak-window, MODULAIR-PM post-peak, AeroTrak coincidence, and SMPS reversal figures
- **`remove_aerotrak_dup_data.py`**: Duplicate AeroTrak timestamp removal
- **`mh_relay_control_log.py`**: HVAC relay control log processing
- **`toc_figure_script.py`**: Table of contents figure for the companion paper (Lima et al. 2026, ACS ES&T Air, https://doi.org/10.1021/acsestair.6c00137); kept to reproduce the published graphic, not run by `regenerate_figures.py`
- **`toc_visual_abstract.py`**: Visual abstract (TOC graphic) for the instrument paper at the ACS size of 3.25 x 1.75 in: schematic floor plan with the smoke path from the barrel through the open overhead garage door to the Morning Room and Bedroom 2. The right half shows schematic (not measured) responses of a photometer, an optical particle counter, and a low-cost sensor to one smoke peak. Writes dated PDF, PNG, and RGB TIF at 600 dpi

#### Data Release (`src/data_release/`)
Builds the public PM data release: one tidy CSV per instrument product plus a manifest and a generated dataset README, written to the MIDAS release directory. No raw data are written or committed, no artifact corrections are applied, and timestamps keep each instrument's native clock. Existing outputs are never overwritten silently; a name collision is versioned with an ISO date suffix. Run under the project environment:

```bash
CONDA_NO_PLUGINS=true conda run -n wui python -m src.data_release.build_release
# subset with --only smps_bedroom2_number,dusttrak
```

- **`build_release.py`**: Orchestrator; runs the per-instrument exporters, writes each product CSV, and records `manifest.csv` (file, rows, date range, source folder)
- **`release_config.py`**: Instrument registry (model, serial number, location, cadence, available burns, output filename); the single source of truth consumed by the exporters, manifest, and README generator
- **`exporters.py`**: Per-instrument `prepare_<instrument>` functions that reshape each raw record to the shared tidy schema (datetime, burn_id, location, instrument, serial_number, then measurement columns with units in the name), reusing existing repository parsers
- **`burns.py`**: Reads the burn log once and tags each record row with the burn it falls on; rows outside any burn day carry an empty `burn_id` so the released file keeps the full continuous record
- **`writers.py`**: Writes each prepared DataFrame with the standard leading column order and UTF-8-with-BOM encoding (so Excel renders the micro sign), versioning any name collision with an ISO date suffix
- **`readme.py`**: Generates `README_dataset.md` from the registry and manifest, documenting the known instrument artifacts rather than correcting them in the data

#### Diagnostic and Testing Scripts (`testing/`)
- **`diagnostic_timestamp_alignment.py`**: Examines raw AeroTrak timestamps and resampling behavior to diagnose merge failures in hourly spatial variation bins
- **`diagnostic_hourly_ratios.py`**: Diagnostic analysis of hourly concentration ratios between instruments
- **`diagnostic_spatial_variation.py`**: Diagnostic checks for spatial variation calculation inputs and outputs
- **`quantaq_5sec_timeseries.py`**: Plots raw MODULAIR-PM 5 s time series with QA/QC flag rendering; establishes the UTC-to-local and per-unit clock-correction conventions reused by the `modulair_5sec_*` analyses

### Reusable Utility Modules (`scripts/`)

The `scripts/` directory contains shared utility modules used across analysis scripts. See [`scripts/README.md`](scripts/README.md) for full documentation.

| Module | Purpose |
|--------|---------|
| `datetime_utils.py` | DateTime handling, time shifts, synchronization |
| `data_filters.py` | Data filtering, quality control, transformations |
| `statistical_utils.py` | Curve fitting, exponential decay, regression |
| `plotting_utils.py` | Standardized Bokeh figure creation |
| `instrument_config.py` | Instrument configs, bin definitions, constants |
| `data_loaders.py` | Instrument-specific data loading functions |
| `spatial_analysis_utils.py` | Spatial variability calculations |
| `metadata_utils.py` | Script metadata and provenance strings |
| `export_smps_total_concentration.py` | Reads raw SMPS files and exports a combined datetime/total-concentration CSV for sharing; configurable for mass or number concentration; also runnable as a standalone script |
| `test_utilities.py` | Validates all shared utility modules (datetime_utils, data_filters, statistical_utils, plotting_utils, instrument_config) with assertions; run to verify environment setup after installation |

### Output

Most analysis scripts generate interactive Bokeh HTML plots saved to the configured `Paper_figures/` output directory. HTML files can be opened in any web browser for interactive data exploration.

## Data Processing Methods

### CADR Calculation

Clean Air Delivery Rate is calculated using first-order exponential decay analysis:

```
C(t) = C₀ × exp(-kt)

CADR = k × V

where:
  C(t) = PM concentration at time t
  C₀   = Initial (peak) concentration
  k    = Decay rate constant (min⁻¹)
  V    = Room volume (m³)
```

### Spatial Variation Metrics
- **Peak Ratio Index (PRI)**: Ratio of peak concentrations between locations
- **Average Ratio**: Time-averaged concentration ratio during the decay period
- **Relative Standard Deviation (RSD)**: Coefficient of variation across locations

### Uncertainty Quantification

Decay rate and CADR uncertainties are propagated through two stages.

**Stage 1: Decay rate uncertainty**

Exponential decay curves are fitted with `scipy.optimize.curve_fit` (non-linear least squares). The 95% confidence interval on the decay rate *k* is derived from the covariance matrix returned by the solver:

```
σ_k = 1.96 × √pcov[1, 1]
```

Fits where the relative standard deviation exceeds 10% (σ_k / k > 0.10) are flagged and excluded from further analysis.

**Stage 2: CADR uncertainty**

CADR is computed as V × (k − k_baseline). Uncertainty is propagated using the range method:

```
σ_CADR = V × [(k + σ_k) − (k_baseline − σ_k_baseline)]
       − V × [(k − σ_k) − (k_baseline + σ_k_baseline)]
       = 2V × (σ_k + σ_k_baseline)
```

where *V* is the effective room volume (m³). When two baseline burns are available, *k_baseline* and *σ_k_baseline* are calculated as an inverse-variance weighted average. CADR-per-CR-box uncertainty is obtained by dividing σ_CADR by the number of CR boxes.

### Statistical Analysis
- Exponential curve fitting with `scipy.optimize.curve_fit`
- Uncertainty propagation for CADR calculations
- Multi-instrument data synchronization
- Baseline subtraction

## Configured Instruments

| Instrument | Model | Purpose | Burns Available |
|-----------|-------|---------|----------------|
| SMPS Bedroom 2 | TSI SMPS (Classifier 3080, DMA 3081, CPC 3772) | Mobility size distribution (9–437 nm) | 1–10 |
| DustTrak | TSI DRX 8533 | Real-time aerosol monitoring | 1–10 (Bedroom 2: burns 1-6, Morning Room: burns 7-10) |
| AeroTrak Bedroom 2 | TSI AeroTrak 9306-V2 OPC | Optical particle counting | 3–10 |
| AeroTrak Morning Room | TSI AeroTrak 9306-V2 OPC | Optical particle counting | 2–10 |
| MODULAIR-PM Bedroom 2 (Portal) | QuantAQ MODULAIR-PM (OPC-N3 + PMS5003) | PM monitoring | 4–10 |
| MODULAIR-PM Morning Room (Portal) | QuantAQ MODULAIR-PM (OPC-N3 + PMS5003) | PM monitoring | 4–10 |
| MODULAIR-PM Bedroom 2 (Raw 5s) | QuantAQ MODULAIR-PM (OPC-N3 + PMS5003) | Raw 5 s SD-card record | 4–10 |
| MODULAIR-PM Morning Room (Raw 5s) | QuantAQ MODULAIR-PM (OPC-N3 + PMS5003) | Raw 5 s SD-card record | 4–10 |
| PurpleAir Morning Room | PurpleAir Classic PA-II | Low-cost PM monitoring | 6–10 |

## Data Availability

The measurement data are not stored in this repository. They are published as Lima, N. M. (2026), Manufactured Housing Wildland-Urban Interface (WUI) Fire Smoke Study Particulate Matter Measurement Data (Version 1.0), National Institute of Standards and Technology, https://doi.org/10.18434/mds2-4284. Download the data set and set `data_root` in `data_config.json` to its location (see `data_config.template.json`).

## Citation

If you use this software, please cite it as:

```bibtex
@software{lima_wui_mh_iaq_2025,
  author       = {Lima, Nathan M. and Poppendieck, Dustin G.},
  title        = {Manufactured Housing Wildland-Urban Interface ({WUI}) Fire Smoke Study: Indoor Air Quality Analysis Tools},
  year         = {2025},
  publisher    = {National Institute of Standards and Technology},
  doi          = {10.18434/mds2-4025},
  url          = {https://github.com/usnistgov/WUI_MH_IAQ}
}
```

### Related Publications

**Journal article** (first of two; second is still in progress):

Lima, N. M., Davis, A. Y., Link, M. F., Cleary, T. G., Falkenstein-Smith, R. L., Robertson, R. L., Emmerich, S. J., Werden, B., DeCarlo, P., and Poppendieck, D. G. (2026). Implications and Impacts of Mitigation Strategies for Wildland–Urban Interface Fire Smoke Exposure in Residential Environments. *ACS ES&T Air*. https://doi.org/10.1021/acsestair.6c00137

```bibtex
@article{lima_wui_mh_iaq_2026,
  author  = {Lima, Nathan M. and Davis, Aika Y. and Link, Michael F. and Cleary, Thomas G. and Falkenstein-Smith, Ryan L. and Robertson, Rileigh L. and Emmerich, Steven J. and Werden, Benjamin and DeCarlo, Peter and Poppendieck, Dustin G.},
  title   = {Implications and Impacts of Mitigation Strategies for Wildland{\textendash}Urban Interface Fire Smoke Exposure in Residential Environments},
  journal = {ACS ES\&T Air},
  year    = {2026},
  doi     = {10.1021/acsestair.6c00137}
}
```

**Measurement database:**

Lima, N. M. (2026). Manufactured Housing Wildland-Urban Interface (WUI) Fire Smoke Study Particulate Matter Measurement Data (Version 1.0) [Data set]. National Institute of Standards and Technology. https://doi.org/10.18434/mds2-4284

```bibtex
@misc{lima_wui_mh_iaq_data_2026,
  author    = {Lima, Nathan M.},
  title     = {Manufactured Housing Wildland-Urban Interface ({WUI}) Fire Smoke Study Particulate Matter Measurement Data},
  year      = {2026},
  version   = {1.0},
  publisher = {National Institute of Standards and Technology},
  doi       = {10.18434/mds2-4284}
}
```

## Contact

- **PI:** [Dustin G. Poppendieck](https://www.nist.gov/people/dustin-poppendieck)
- **Researcher / Code Developer:** [Nathan M. Lima](https://www.nist.gov/people/dr-nathan-lima)
- **NIST Organizational Unit:** [Engineering Laboratory](https://www.nist.gov/el)
- **Division:** [Building Energy and Environment Division](https://www.nist.gov/el/beed)
- **Group:** [Indoor Air Quality and Ventilation Group](https://www.nist.gov/el/beed/indoor-air-quality-ventilation)
- **Email:** nathan.lima@nist.gov

## Acknowledgments

This research was conducted at the National Institute of Standards and Technology (NIST) as part of the [Indoor Air Quality and Ventilation Group](https://www.nist.gov/el/beed/indoor-air-quality-ventilation) and [Wildland-Urban Interface Fire Group](https://www.nist.gov/el/fire/wildland-urban-interface-fire).

Data collection period: April – June 2024

## License

This software was developed by employees of the National Institute
of Standards and Technology (NIST), an agency of the Federal
Government and is being made available as a public service. Pursuant
to [Title 17 United States Code Section 105][usc-17], works of NIST
employees are not subject to copyright protection in the United
States. This software may be subject to foreign copyright. Permission
in the United States and in foreign countries, to the extent that
NIST may hold copyright, to use, copy, modify, create derivative
works, and distribute this software and its documentation without
fee is hereby granted on a non-exclusive basis, provided that this
notice and disclaimer of warranty appears in all copies.

See [LICENSE.md](LICENSE.md) for the full NIST licensing statement.


<!-- Link definitions -->

[18f-guide]: https://github.com/18F/open-source-guide/blob/18f-pages/pages/making-readmes-readable.md
[cornell-meta]: https://data.research.cornell.edu/content/readme
[gh-cdo]: https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners
[gh-mdn]: https://github.github.com/gfm/
[gh-nst]: https://github.com/usnistgov
[gh-odi]: https://odiwiki.nist.gov/ODI/GitHub.html
[gh-osr]: https://github.com/usnistgov/opensource-repo/
[gh-ost]: https://github.com/orgs/usnistgov/teams/opensource-team
[gh-rob]: https://odiwiki.nist.gov/pub/ODI/GitHub/GHROB.pdf
[li-bsd]: https://opensource.org/licenses/bsd-license
[li-gpl]: https://opensource.org/licenses/gpl-license
[li-mit]: https://opensource.org/licenses/mit-license
[nist-code]: https://code.nist.gov
[nist-disclaimer]: https://www.nist.gov/open/license
[nist-s-1801-02]: https://inet.nist.gov/adlp/directives/review-data-intended-publication
[nist-open]: https://www.nist.gov/open/license#software
[usc-17]: https://www.copyright.gov/title17/
[wk-rdm]: https://en.wikipedia.org/wiki/README
