# climex-check

[![CI](https://github.com/fanfan987/climex-check/actions/workflows/ci.yml/badge.svg)](https://github.com/fanfan987/climex-check/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Open-source diagnostic benchmarks & silent-bug detectors for extreme heatwave and compound hot-dry climate analysis in Python.**

Part of **[ClimExPack](https://fanfan987.github.io/climex-check/)** — reviewer-proof extreme climate analysis kits.

---

## Why `climex-check`?

Modern AI coding tools can generate Python climate scripts in seconds—but they frequently introduce **silent scientific bugs** that do not raise exceptions yet invalidate trends or get flagged by journal reviewers:

| # | Pitfall | Why Reviewers Reject It | Try in Colab |
| :-: | :--- | :--- | :---: |
| 1 | **TX90p Base-Period Step-Jump** | Naive in-sample percentiles create a `+0.89 pp` artificial jump on zero-trend AR(1) series (Zhang et al., 2005). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fanfan987/climex-check/blob/main/pitfalls/01_tx90p_zhang2005_bootstrap.ipynb) |
| 2 | **SPEI PET Warming Bias** | Thornthwaite PET over-responds to +2 °C warming by **2.44×** vs. radiation-constrained PET (Sheffield et al., 2012). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fanfan987/climex-check/blob/main/pitfalls/02_spei_pet_warming_bias.ipynb) |
| 3 | **CMIP6 Calendars, Units & `cos(lat)` Weights** | Mixing `noleap`/`360_day` calendars, missing the `86,400` flux factor, or omitting `cos(lat)` weights distorts global means. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fanfan987/climex-check/blob/main/pitfalls/03_calendar_and_area_weighting.ipynb) |

*(Pitfalls #4–#8—land-sea masks, lag-1 autocorrelation, FDR field significance, cross-timescale hot-dry matching, and `scipy.stats.genextreme` shape-sign convention—are scheduled for `v1.0`.)*

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
climex-check demo
```

## Citation

If you use `climex-check` to verify your extreme-climate pipeline, please cite it using [`CITATION.cff`](CITATION.cff) (Zenodo DOI will be added at `v1.0`).

---

## Need the Full Gridded Production Pipeline?

`climex-check` diagnoses **what went wrong** on single-point or small synthetic benchmarks.  
If you need the full gridded, `dask`-chunked **ERA5 / CMIP6 Heatwave & Compound Hot-Dry Analysis Kit** (multi-definition heatwaves, multi-PET SPEI, compound PR, modified MK/Sen + FDR field significance, 4 journal-ready Cartopy templates, Colab links, and walkthrough videos), visit the **[ClimExPack Landing Page](https://fanfan987.github.io/climex-check/)**.
