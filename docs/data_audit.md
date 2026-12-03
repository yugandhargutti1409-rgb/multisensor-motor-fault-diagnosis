# Data audit: Paderborn KAt bearing dataset

Status: verified from the official website, the official file server, and the actual downloaded
files. Machine-generated tables for the full dataset: `reports/full/audit_tables.md`,
`artifacts/runs/full/data/{manifest.csv,bearings.csv,audit.json}`.

## Source, access terms, citation
- Website: KAt-DataCenter, Chair of Design and Drive Technology, Paderborn University
  (`https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter`; pages "Data Sets and Download",
  "Operating conditions", "Test rig and measurement equipment", "Bearing damage").
- Files: `https://groups.uni-paderborn.de/kat/BearingDataCenter/<CODE>.rar`, 32 archives listed
  (K001-K006, KA01/03/04/05/06/07/08/09/15/16/22/30, KB23/24/27, KI01/03/04/05/07/08/14/16/17/18/21),
  152-178 MB each (~5.1 GB). `readme_versions.txt` records one correction (KI03 fact sheet, 2016-07-13).
- License (website): Creative Commons Attribution-NonCommercial 4.0; non-commercial academic use with
  citation of the source; commercial use requires contacting the author.
- Citation: C. Lessmeier, J. K. Kimotho, D. Zimmer, W. Sextro, "Condition Monitoring of Bearing Damage
  in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark
  Data Set for Data-Driven Classification," Proc. European Conference of the PHM Society, 2016
  (papers.phmsociety.org, article 1577). Plus the KAt-DataCenter reference requested by the site.
- Note: the paper PDF could not be text-extracted in this environment, so labels were **not** taken
  from the paper's tables; they come from the per-bearing fact sheets shipped inside each archive.

## Actual file structure (verified on the downloaded archives)
```
<CODE>/<CODE>.pdf                     fact sheet "Profile of rolling bearing damage" (labels)
<CODE>/measuring_log_<CODE>.pdf       present for some bearings (e.g. K001): rig, sensors, rates
<CODE>/<COND>_<CODE>_<rep>.mat        4 conditions x 20 repetitions = 80 files per bearing
```
Each `.mat` holds one struct named like the file with fields `Info, X, Y, Description`.
`X` = time axes: `Mech_4kHz` (16001 samples / 4 s), `HostService` (~256001 samples), `Temp_1Hz` (5).
`Y` = 7 channels: `force, speed, torque` (Mech_4kHz), `phase_current_1, phase_current_2,
vibration_1` (HostService), `temp_2_bearing_module` (Temp_1Hz); each with an `XIndex` into `X`.
Units fields are empty in the files (no physical units recorded in the .mat).

## Channels and sampling (verified)
| modality | channels used | raster | rate |
|---|---|---|---|
| vibration | `vibration_1` (accelerometer at bearing housing, PCB 336C04 per measuring log) | HostService | 64 kHz |
| motor current | `phase_current_1`, `phase_current_2` (LEM CKSR 15-NP, 25 kHz 4th-order Bessel filter) | HostService | 64 kHz |
| not used | force, speed, torque (4 kHz); bearing-module temperature (1 Hz) | | |

Rate verification: median Δt of the HostService time vector = 15.625 µs (64 kHz) in every file;
the timestamps are quantized host-clock ticks (see "Timing anomalies" below), so the documented
64 kHz is used as the sampling rate. Implemented rule (`src/motor_fault/data/paderborn.py`,
`FS_TOLERANCE = 0.03`): a recording whose timestamp-derived mean rate (N-1)/(t_end-t_0) deviates by
more than 3 % from 64 kHz is a timing anomaly and is excluded (listed, not imputed); a time axis
that is not strictly increasing is rejected. There is no per-step jitter test. (An earlier version
of this document described a 0.1 % rate / 5 %-of-Δt jitter rule; that rule was never applied by the
code that produced the study.)
The measuring log states "motor current sampling frequency: 64 kHz", "vibration sampling
frequency: 64 kHz".

**Synchronization:** vibration and both currents carry the *same* `XIndex` (the HostService raster) and
have identical lengths in every file, i.e. they are stored on one common time axis; the website
describes them as "synchronously measured". Pairing is therefore by sample index. The reader
refuses files where the channels point at different time axes or differ in length.

**Signal lengths:** ~4 s per recording; HostService length varies slightly between files
(256000-261196 samples in the bearings inspected). The cache truncates all recordings to the
shortest length in the manifest after decimation (tail of at most ~2 % discarded) and trims 10 ms at
each end to remove decimation edge transients.

## Operating conditions (website + measuring log)
| id | speed (rpm) | load torque (Nm) | radial force (N) |
|---|---|---|---|
| N15_M07_F10 | 1500 | 0.7 | 1000 |
| N09_M07_F10 | 900 | 0.7 | 1000 |
| N15_M01_F10 | 1500 | 0.1 | 1000 |
| N15_M07_F04 | 1500 | 0.7 | 400 |
Condition ids are parsed from the documented filename pattern; operating-condition values come from
the website table (not from the measured speed/torque/force channels).

## Fault labels (from fact sheets, not filenames)
The parser reads each `<CODE>.pdf`: a sheet **without** a damage section ("Number of damages" absent)
is a healthy reference bearing; otherwise the `Component` row gives the damaged ring(s) (OR / IR),
`Mode` gives artificial vs. fatigue / plastic deformation (real damage from the accelerated lifetime
test), plus `Damage method`, `Extent of damage`, `Damage combination` (S single, R repetitive, M multiple).

Verified fact-sheet anomaly: **KA08** lists `Component AR` although the legend defines only OR/IR;
"AR" (German *Außenring*) is mapped to OR explicitly and recorded in `factsheet_anomalies`.

Primary task: **3-class {healthy, outer_ring, inner_ring}**. Bearings whose fact sheet lists damage on
both rings ("combined") are **excluded** from the primary task because a single location label would
be ambiguous. These are KB23, KB24, KB27 **and KI04, KI14**: the KI04/KI14 sheets list fatigue pitting
on the inner ring plus a plastic-deformation indentation on the outer ring (`Component IR OR`), so the
"KI" prefix alone would have mislabelled them. Optional task (implemented, `dataset.task: binary`): healthy vs.
any damage on all 32 bearings. Damage extent is recorded in the manifest but **not** used as a
label (severity classes would be very unbalanced and mix artificial and real damage).

Aggregate fault recall = recall of "any fault" (OR or IR) vs. healthy; per-class recall is also reported.

## Class balance
Generated: `reports/full/audit_tables.md`, `artifacts/runs/full/data/audit.json`.

| level | healthy | outer ring | inner ring | excluded (combined) |
|---|---|---|---|---|
| bearings | 6 | 12 (7 artificial, 5 real) | 9 (5 artificial, 4 real) | 5 |
| recordings in manifest | 480 | 960 | 720 | 400 |
| recordings usable (cache) | 477 | 928 | 698 | - |
| windows (15 per usable recording, 0.256 s) | 7155 | 13920 | 10470 | - |

Inner-ring artificial: KI01, KI03, KI05, KI07, KI08; inner-ring real: KI16, KI17, KI18, KI21.
Outer-ring artificial: KA01, KA03, KA05, KA06, KA07, KA08, KA09; outer-ring real: KA04, KA15, KA16, KA22, KA30.
After exclusions (below) the cache holds 2103 recordings / 31545 windows; exact per-class window
counts per split are in `artifacts/runs/full/protocol_*/fold_*/subset_sizes.json`.

## Missing / unusable data
Full-dataset audit (all 32 bearings, 2560 files):
- no missing repetitions; no non-finite samples; no zero-variance channels;
- **1 unreadable file**: `KA08/N15_M01_F10_KA08_2.mat` (scipy: "Expecting matrix here"); re-extraction
  gives a byte-identical file whose size matches the archive listing, i.e. the defect is in the
  published archive. Excluded and listed (`unreadable_files`).
- **Timing anomalies**: HostService timestamps are host-clock ticks quantized to ~0.43 µs
  (alternating 15.398 / 15.826 µs steps). Most files have 256000-256003 samples for 4.0 s, but some
  contain up to 299038 samples over the same span, with bursts of very short (~4.3 µs) steps
  (up to 17 % of steps). Physical meaning cannot be verified from documentation. Rule: nominal 64 kHz
  (measuring log) is used; recordings whose timestamp-derived rate (N-1)/(t_end-t_0) deviates by more
  than 3 % from 64 kHz are excluded (66 files overall; 56 within the 3-class task, spread over 22
  bearings, max 9 for KA03). Listed in `audit.json` -> `timing_anomalies`.
- Remaining files: duration 3.91-4.0 s; all are truncated to the shortest kept recording.
- Nothing is imputed; excluded recordings are listed in the cache `meta.json`.

## Known caveats
- Healthy bearings are only 6 physical bearings; every healthy-class estimate rests on them.
- Artificial and real damages differ systematically; per-bearing results are reported so that
  artificial-vs-real effects are visible.
- The four conditions share the same physical bearings, so condition shift (protocol B) is evaluated
  on held-out bearings *and* a held-out condition.
