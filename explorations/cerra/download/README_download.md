# CERRA downloads for the precipitation pilot

These are the scripts exactly as they were run on the Notre Dame cluster (in `~/geo_setup/cerra/`, as `crc/cerra_code/` of
the working repository; relative paths in them refer to that location). The only edit is a path substitution:

| Placeholder | Meaning |
|---|---|
| `<REPO>` | the repository checkout |
| `<SETUP>` | `~/geo_setup` |
| `<GROUP_SPACE>` | the group work directory used for temporary GRIB files |
| `<KRB5_CCACHE>` | the Kerberos cache file |
| `<USER>` | the cluster user name |
| `<JOBn>` | a cluster job id |
| `<PYTHON_PREFIX>` | the installation prefix of the cluster's Python 3.12 module |

The shell scripts (`*.sh`) are a record of what ran and contain these placeholders literally; they are not meant to
run elsewhere. To rerun a download, use the Python command lines given below, with the environment variables of the
next table set (an unset placeholder default would create a folder named after it).

| Variable | Used by | Meaning |
|---|---|---|
| `PRECIP_OUT` | `download_precip_history.py`, `download_precip_onerequest.py` | Alpine output folder; a region's folder is `PRECIP_OUT_<region>` |
| `EXTRA_REGIONS` | same | comma-separated extra crops of the same request: `carpathians,pyrenees` |
| `SKIP_ALPS` | `download_precip_onerequest.py` | `1` to write only the extra regions |
| `TMPROOT` | `download_precip_onerequest.py` | folder for the temporary GRIB files (several GB per request) |

No credentials are in any file. CDS credentials are read at run time from `~/.cdsapirc`, which is not committed.

**Environment:** Python 3.12.15, cdsapi 0.7.7, ecmwf-datastores-client 0.6.0, xarray 2026.9.0, cfgrib 0.9.15.1, eccodes 2.50.1, numpy 2.5.5, netCDF4 1.7.5.1.post1.

**Scheduler:** jobs were submitted to SGE (queue `long`, 1 slot) through the submit wrapper `<SETUP>/qsub_cap/qsub`, which passes arguments to `qsub`.

**Years:** none of the scripts downloads 2020 or later. Each precipitation script refuses to.

## Requests

### Request A: precipitation, all precipitation files

| Key | Value |
|---|---|
| dataset | `reanalysis-cerra-land` |
| variable | `total_precipitation` |
| level_type | `surface` |
| product_type | `analysis` |
| time | `06:00` |
| data_format | `grib` |
| days | all |
| area | none (full CERRA domain; cropped locally, see below) |

`time 06:00` is the 24 h accumulation ending at 06 UTC.

### Request B: static grid fields

| Key | Value |
|---|---|
| dataset | `reanalysis-cerra-single-levels` |
| variable | `orography`, or `land_sea_mask` plus `orography` |
| level_type | `surface_or_atmosphere` |
| data_type | `reanalysis` |
| product_type | `analysis` |
| date and time | 2015-01-01, `00:00` |
| data_format | `grib` |

### Local crop

The `crop()` function is identical in every script. It keeps the bounding rectangle, on the native Lambert grid, of the cells whose latitude and longitude fall inside a box. Longitudes are mapped to the range −180 to 180 first.

| Region | Latitude | Longitude | Grid size |
|---|---|---|---|
| Alps | 44.0–47.5 | 6.0–14.0 | 74 × 117 |
| Carpathians | 44.0–50.5 | 16.5–28.0 | 159 × 179 |
| Pyrenees | 40.5–45.0 | −4.0–6.0 | 105 × 157 |

### Output format

- One NetCDF file per month: `tp_YYYYMM.nc`.
- Variable `tp`, float32, dims (time, y, x), units mm.
- Compression: zlib, level 4.
- Each file is checked to have the correct number of days for its month.
- Folder naming: the Alpine folder is `PRECIP_OUT`; a region folder is `PRECIP_OUT_<region>`.

## Scripts in run order

### 1. Alpine orography

- **Script:** `download_orography.py` (job script `orography.sh`, job `cerra_orog`, 2026-11-23).
- **Request:** B with `variable orography`.
- **Output:** `<REPO>/data/cerra/orography.nc` (Alpine crop).
- **Command:**
  ```
  qsub orography.sh
  # which runs:
  python -u download_orography.py
  ```

The Alpine land-sea mask and orography that the pilot reads (`explorations/cerra/confirmation/archive_test/grid/`) were not downloaded by these scripts: they were downloaded earlier with the same request B (land-sea mask and
orography, 2015-01-01 00 UTC) and committed with the design of the first stage (`confirmation/archive_test/DESIGN.md`). Step 3 below checks this download against them (identical).

### 2. Alpine precipitation, 2015–2019

- **Script:** `download_precip_history_v0.py`. This is the version that ran: one request per month, Alps only. It was saved under this name when step 4 edited the script.
- **Job:** `precip_history.sh` (`cerra_precip`), 2026-11-23 23:37 to 2026-11-24 00:28 EST, rc=0.
- **Request:** A, one request per month (`year [Y]`, `month [M]`, `day` = the days of the month).
- **Output:** `<REPO>/data/cerra/precip_history/tp_201501.nc` … `tp_201912.nc` (60 files).
- **Command:**
  ```
  qsub precip_history.sh
  # which runs:
  python -u download_precip_history.py 2015 2019
  ```

### 3. Land-sea mask and orography for all three regions

- **Script:** `download_region_grids.py`, 2026-11-24 to 26. It was already committed here with its log `region_grids.log`.
- **Request:** B, with `variable [land_sea_mask, orography]` in a single request.
- **Output:** `<REPO>/data/cerra/grid_{alps,carpathians,pyrenees}/{land_sea_mask,orography}.nc`.
- **Check:** the Alpine crop is compared with `confirmation/archive_test/grid`; the result is in the log.

### 4. Alpine precipitation 1985–2014, and Carpathians and Pyrenees 1985–2019

This step had three phases.

**(a) First job: one request per month, Alps only.**
- Job <JOB1>, `precip_1985_2014.sh`, 1985–2014.
- Submitted 2026-11-24 13:21 EST, before `EXTRA_REGIONS` was added to the job script. It ran the code of `download_precip_history_v0.py`.
- It wrote only `precip_history_1985_2014/tp_198501.nc` (Alps).

**(b) Restart with the two extra regions, then four parallel monthly jobs.**
- At 20:03 EST, `restart_precip_with_regions.sh` deleted job <JOB1> and withdrew its queued CDS request (`cds_delete_new.py 10`).
- It resubmitted `precip_1985_2014.sh` as job <JOB2>.
  - From then on, the job ran `download_precip_history.py`, the current version: the same monthly request, with the Carpathian and Pyrenean crops written from that same request.
  - The current job script sets:
    ```
    EXTRA_REGIONS=carpathians,pyrenees PRECIP_OUT=<REPO>/data/cerra/precip_history_1985_2014 \
      python -u download_precip_history.py 1985 2014
    ```
- At 20:54 EST, three more monthly jobs (`precip_chunk.sh`, `precip_chunk4.sh`) were added:

  | Command | Job | Years |
  |---|---|---|
  | `qsub -o precip_1993_2000.log precip_chunk.sh 1993 2000 <REPO>/data/cerra/precip_history_1985_2014` | <JOB3> | 1993–2000 |
  | `qsub -o precip_2001_2009.log precip_chunk.sh 2001 2009 <REPO>/data/cerra/precip_history_1985_2014` | <JOB4> | 2001–2009 |
  | `qsub precip_chunk4.sh` (2010–2014, then 2015–2019 into `precip_history`) | <JOB5> | 2010–2019 |

- The monthly jobs wrote only these files before step (c):
  - 1985-01 (Carpathians, Pyrenees)
  - 1985-02 (all three regions)
  - 1993-01, 2001-01, 2010-01 (Carpathians and Pyrenees; the Alpine files for these months were written in step (c))

**(c) Switch to one request per chunk.** CDS queue waits were about 6 h per request.
- On 2026-11-25, `switch_to_yearly.sh` waited for each monthly job to finish its pending month. It then:
  1. deleted the job;
  2. withdrew that job's next monthly CDS request (`cds_delete_match.py Y M 15`, run 3 times);
  3. resubmitted the same years with `precip_yearly.sh` or `precip_yearly4.sh`.
- Both job scripts run `download_precip_onerequest.py`.
  - It makes one request A with `year` = all years still missing a file, `month` 01–12 and `day` 01–31. CDS drops dates that don't exist.
  - It splits the result locally into the same monthly files.

  | Command | Job | Ran (EST, rc=0) |
  |---|---|---|
  | `qsub -o precip_yearly_1985.log precip_yearly.sh 1985 1992 <REPO>/data/cerra/precip_history_1985_2014` | <JOB6> | 11-26 05:44 to 18:23 |
  | `qsub -o precip_yearly_2001.log precip_yearly.sh 2001 2009 <REPO>/data/cerra/precip_history_1985_2014` | <JOB7> | 11-26 13:03 to 20:12 |
  | `qsub -o precip_yearly_1993.log precip_yearly.sh 1993 2000 <REPO>/data/cerra/precip_history_1985_2014` | <JOB8> | 11-26 15:18 to 20:58 |
  | `qsub -o precip_yearly_2010.log precip_yearly4.sh` (2010–2014 into `precip_history_1985_2014`, then 2015–2019 into `precip_history`) | — | 11-26 16:14 to 22:24 |

  Each job runs:
  ```
  SKIP_ALPS=0 EXTRA_REGIONS=carpathians,pyrenees PRECIP_OUT=<dir> python -u download_precip_onerequest.py Y0 Y1
  ```
- `download_precip_onerequest.py` never overwrites an existing file. It recomputes the file from the new request and compares.
  - 66 existing files were compared: the 60 Alpine 2015–2019 files from step 2 and the 6 Alpine and regional files from (a) and (b).
  - All 66 matched: same shape and time stamps, and a maximum absolute difference of 0.0.
- `download_precip_yearly.py` (one request per year) was written as an intermediate version but was never run, so it is not included.

**Outputs:**

| Folder under `<REPO>/data/cerra/` | Contents |
|---|---|
| `precip_history_1985_2014` | Alps 1985–2014, 360 files |
| `precip_history_1985_2014_carpathians` | Carpathians 1985–2014, 360 files |
| `precip_history_1985_2014_pyrenees` | Pyrenees 1985–2014, 360 files |
| `precip_history_carpathians` | Carpathians 2015–2019, 60 files |
| `precip_history_pyrenees` | Pyrenees 2015–2019, 60 files |

These folders were committed to the working repository, not to this one (the raw fields are not redistributed). There
the regional crops were kept as the 74 × 117 windows written by `window_sources.py`; the pilot's stages crop the
regional folders themselves with `explorations/cerra/confirmation/scaling_test/windows.json`, so step 5 is optional.

### 5. Windows for the Carpathians and Pyrenees

- **Script:** `window_sources.py` .
- **Command:** `python window_sources.py <REPO>/data/cerra <REPO>/data/cerra`
- **Output:** `precip_window_{carpathians,pyrenees}/`, cut to the windows in `explorations/cerra/confirmation/scaling_test/windows.json`.

## Caveats

- The job scripts are in their current state. `precip_1985_2014.sh` gained `EXTRA_REGIONS` at the 20:03 restart in step 4(b); its earlier version for job <JOB1> was not kept.
- `precip_yearly.sh` was last changed on 2026-11-26 at 15:18 EST. Job <JOB8> was submitted that same minute, while the scripts for jobs <JOB6> and <JOB7> had been copied by SGE at their submission, earlier.
- All four start lines in the logs have the identical format, `years Y0-Y1 out DIR skip_alps 0`, so all four ran the same command line.
