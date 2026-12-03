# Data card

**Dataset:** Paderborn University KAt-DataCenter bearing dataset (Lessmeier et al., PHM Europe 2016).
**License:** CC BY-NC 4.0 (non-commercial academic use with citation). Raw data are not redistributed
by this repository; `scripts/download_paderborn.py` fetches them from the official server.

| item | value (verified; see `docs/data_audit.md`) |
|---|---|
| test rig | PMSM drive (Hanning 425 W), torque shaft, test bearing module, flywheel, load motor |
| bearings | 32 physical 6203 deep-groove ball bearings: 6 healthy, 12 artificial damage, 14 lifetime-test damage |
| recordings | 80 per bearing = 4 operating conditions x 20 repetitions, ~4 s each |
| signals used | `vibration_1` (64 kHz), `phase_current_1`, `phase_current_2` (64 kHz, same time axis) |
| signals unused | radial force, speed, torque (4 kHz), bearing-module temperature (1 Hz) |
| labels | from per-bearing fact sheets: damaged ring (OR/IR/both), damage origin, method, extent |
| primary task | 3-class healthy / outer ring / inner ring on 27 bearings (6 / 12 / 9); 5 combined-damage bearings excluded (KB23, KB24, KB27, KI04, KI14 — both rings damaged per fact sheet) |
| excluded recordings | 1 unreadable file (KA08, defective in the published archive); 56 recordings of the 3-class task whose timestamp-derived rate deviates > 3 % from 64 kHz; 2103 recordings / 31,545 windows remain |
| optional task | binary healthy vs. damaged on all 32 bearings (`dataset.task: binary`) |

**Intended use here:** controlled benchmark of multisensor diagnosis and sensor-failure handling
under bearing-grouped evaluation.

**Not representative of:** other machines, motors, bearing types, mounting positions, sensor
hardware, speeds/loads outside the 4 settings, naturally occurring sensor faults, or field noise.
Artificial damages (EDM, drilling, engraving) differ from naturally developed damage; 14 bearings
have damage produced by an accelerated lifetime test, which is closer to, but still not, field damage.

**Known data caveats:** only 6 healthy bearings; host-timestamp quantization and slight per-file
sample-count variation (nominal 64 kHz used; effective timestamp rate recorded per recording;
recordings deviating by more than 3 % are excluded);
no physical units stored in the files; KA08 fact sheet uses "AR" for the outer ring.

**Derived artifacts:** `manifest.csv` (one row per recording: bearing_id, recording_id, condition_id,
labels, channel availability, sample counts, timestamp rate, source path), the decimated cache
(`data/cache/<key>/`, keyed by manifest fingerprint and preprocessing parameters), and `splits.json`.
