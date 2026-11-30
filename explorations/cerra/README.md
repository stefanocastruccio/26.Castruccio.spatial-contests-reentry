# Precipitation pilot competition (CERRA-Land, Alps)

This is the pilot competition of the paper (main text Section 5, Figure 4; Supporting Information Section S5). It
predicts daily precipitation over the Alps from the CERRA-Land reanalysis, on a 74 x 117 grid of 5.5 km cells (7,670 land
cells).
- On each test day, a sparse network of land cells is observed (2% or 0.5%) and every other land cell is predicted.
- The entrants may train on an archive of past daily fields: 3, 10 or 30 years, ending in 2019.
- Choices are made on validation days of 2020.
- Scores are computed on the 983 wet days of 2021-2025.

The procedure was frozen, with four checks of its conclusions, before any field of 2020 or later was opened.

| Path | Contents |
|---|---|
| `confirmation/` | The run the paper reports. Start with `README.md`, then `FACTS.md`. It holds the frozen design and its deviations (`DESIGN.md`), the validation choices (`SELECTIONS.md`), the scripts and commands (`SCRIPTS.md`), the git history (`GITLOG.txt`), logs, the scores in `ext_test/out/` and the fingerprints of the predictions, committed before scoring (`ext_test/predictions_sha256.txt`). |
| `download/` | The scripts that fetched the CERRA-Land fields, with `README_download.md`. |

`DESIGN.md` and `FACTS.md` refer to the folders the procedure was developed in (`../ext_test`, `../full_test` and the
other development stages). They are not part of this repository: the scripts were copied unchanged into
`confirmation/`, and only their years and paths were edited (`SCRIPTS.md`).

**Data.** CERRA-Land daily total precipitation (Copernicus Climate Change Service, Climate Data Store,
`reanalysis-cerra-land`, doi:10.24381/cds.a7f3cd0b), with the CERRA land-sea mask and orography
(`reanalysis-cerra-single-levels`). The raw fields are not redistributed, and the fields of 2026 and later were never
read. The per-day predictions (about 70 GB) and the trained diffusion models are not included either, so the scoring
cannot be rerun from this repository alone.

**From the scores to Figure 4.**
1. `python3 tools/cerra_pilot_inputs.py` copies the scores, the per-cell scores and the grid from `confirmation/` to
   `data/cerra_pilot/`. They are committed there.
2. `cd paper && python3 make_cerra_fig.py` draws Figure 4 and writes Supporting Information Tables S6-S8 and
   `paper/tables/cerra_days.tex`. This is also run by `make figures`.
