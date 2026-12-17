# Scorecard methodology

This page covers what every scorecard shares. Each model page adds only what is
specific to that model.

## Campaign

The global models share one campaign:

- **Initial conditions**: 48 in 2025, four a month on days 1, 8, 15, and 22,
  at 00, 06, 12, and 18 UTC respectively.
- **Horizon**: 14 days, at the model's own time step.
- **Truth**: the ERA5 reanalysis from the ARCO archive.
- **Ensembles**: each probabilistic model runs its own ensemble size, listed on
  its page.

Regional models, such as StormCast, run event campaigns around named weather
events instead. Their pages list the events and their truth.

## Scoring

The recipe scores every grid point, weights it by the cosine of latitude, and
averages over the initial conditions. Regional models on a projected grid
weight every grid point the same. Each variable keeps its own units.

| Metric | What it measures | Units |
| --- | --- | --- |
| RMSE, MAE | error of a single forecast, one member for an ensemble | variable's |
| Log spectral distance | error in the power spectrum, whole globe only | dB |
| RMSE (ensemble mean) | error of the ensemble mean | variable's |
| CRPS | error of the full ensemble distribution | variable's |
| Spread | square root of the mean ensemble variance | variable's |
| Spread / Skill | Spread over RMSE (ensemble mean), 1.0 for a calibrated ensemble | none |

Both RMSE curves and Spread take the square root after averaging over the
initial conditions, so they carry the variable's units. For RMSE, MAE, log
spectral distance, RMSE (ensemble mean), and CRPS, lower is better.
Deterministic models report the deterministic metrics only.

## Initializations

Forecasts start from ERA5 by default. Some models also have runs from other
analyses, and the plot's Initialization selector switches between them.

- **ERA5**: the default run. ERA5 gives both its initial conditions and its
  truth.
- **HealDA v2**: the same 2025 initial conditions, started from HealDA v2
  analyses. HealDA is an AI data assimilation model. A network on a HEALPix
  mesh turns a window of raw conventional and satellite observations from the
  NNJA archive into a global analysis. ERA5 stays the truth. Inputs that
  HealDA does not produce, such as six-hour precipitation, come from ERA5.
- **IFS**: a separate 2026 scorecard. The IFS HRES analyses of ECMWF open data
  give both its initial conditions and its truth, so the plot draws no ERA5 run
  and no baselines beside it. Its 17 initial conditions run every 54 hours from
  2026-10-20 12 UTC to 2026-11-25 12 UTC. From the 2026-10-20 06 UTC cycle on,
  the open data carries every input the models need except sea ice and
  sea-surface temperature. Those come from ERA5T and are not scored. The
  six-hour precipitation truth is the 0 to 6 h accumulation of the previous IFS
  cycle.

The plot opens the HealDA v2 and IFS runs on their 06 and 18 UTC initial
conditions. At these hours, HealDA v2 and IFS Analysis use observations up
to 3 hours before the initial time, which makes it comparable to ERA5. ERA5 
uses a longer lookahead at 00/12. The Init hour selector switches to all
hours or to one hour.

## Reading the plot

Pick a metric, variable, and level, then hover for the exact value at each
lead time. The other selectors appear when a run has the data:

- **Initialization** and **Year**: switch between the runs above.
- **Region**: continental and latitude-band subsets of the globe.
- **Month**: initial conditions grouped by calendar month or by season (DJF,
  MAM, JJA, SON), drawn against the all-month curve.
- **Init hour**: initial conditions grouped by synoptic cycle, or 06 and 18
  UTC together, drawn on their own.
- **Event**: skill during a named weather event, inside its time window and
  its region.
- **View**: the per-initial-condition heat map of RMSE or CRPS, instead of the
  curves averaged over initial conditions.
- **Baseline**: persistence and climatology reference forecasts, dashed. They
  appear for global models scored against ERA5.

Only one of Region, Month, Init hour, and Event applies at a time. Baselines
always cover the whole grid and all initial conditions.

## Data and reproducibility

The [Earth2Studio assets dataset](https://huggingface.co/datasets/nvidia/earth2studio-assets/tree/main/scorecard)
on Hugging Face holds the numbers behind every plot, in one folder for each
model and initialization. The
[scorecard recipe](https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval/scorecard)
produces them and documents how to score another model. The
[evaluation recipe](https://github.com/NVIDIA/earth2studio/tree/main/recipes/eval)
runs the inference and the metrics. Each model page lists the run and
environment behind its numbers.
