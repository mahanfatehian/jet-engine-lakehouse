# Operator watch

How a planner decides whether to pull an engine, and how to tell a bad prediction from a
broken stream. The rules below are the ones in code. A change to a threshold that does not
update this page fails the contract tests named with each rule.

## Shop queue

`rpt_engine_removal_plan` is one row per engine. Grafana charts it on **Removal Planning**
(`infrastructure/grafana/dashboards/removal-planning.json`). The shop CSV
(`data_science/removal_export.py`) uses the same columns, most urgent first.

| `removal_action` | Urgency | When |
|---|---|---|
| `REMOVE_NEXT_SLOT` | 0 | Aged RUL is inside the failure horizon (default 25 cycles), or the escalated band is HIGH, and the supporting sensors are trusted |
| `PLAN_REMOVAL` | 1 | Aged RUL is inside twice the horizon, or the band is MEDIUM, or a next-slot call was downgraded because a supporting sensor is degraded |
| `HOLD_UNTRUSTED` | 2 | The platform will not pull the engine on this number |
| `CONTINUE` | 3 | Aged RUL is beyond twice the horizon and the band is LOW |
| `NOT_IN_SERVICE` | 4 | Registry status is FAILURE or MAINTENANCE_RESET. The engine is already off wing |

`predicted_rul_cycles_adjusted` is the model's remaining cycles minus the cycles flown since
the scored pulse, floored at 0. Use that column, not the raw model output, next to
`current_cycle`. The horizon is `rul_failure_horizon_cycles` (`RUL_FAILURE_HORIZON_CYCLES`,
default 25).

### Why a row is held

| `removal_reason` | Meaning |
|---|---|
| `STALE_TELEMETRY` | The fleet board's stale flag is set, or the engine never reported a pulse |
| `NO_PREDICTION` | There is no finite aged RUL |
| `STALE_PREDICTION` | The score is missing a time, is in the future, or is older than 900 seconds |
| `SENSORS_UNUSABLE` | Two or more of EGT, vibration and oil pressure are unusable |
| `SENSORS_DEGRADED` | A next-slot removal was downgraded; one supporting channel is degraded or unusable |
| `ALREADY_DOWN` | Not a hold. The engine is off wing |

A stale telemetry row stays `STALE_TELEMETRY` even when the sensors are also unusable. Fix
the feed before reading the RUL. Do not schedule a removal from a `HOLD_UNTRUSTED` row.

The shop CSV adds `planning_slot` from `predicted_rul_hours_adjusted`
(`data_science/planning_slot.py`): `THIS_SHIFT` up to 12 hours, `NEXT_DAY` up to 24,
`THIS_WEEK` up to 168, `LATER` after that. A missing hour count is `UNKNOWN`, not `LATER`.

## Sensor trust

`int_latest_sensor_trust` grades the latest pulse of the current lifecycle. The Python
spec is `data_science/sensor_trust.py`; the SQL macros in `analytics/macros/sensor_trust.sql`
use the same bounds and the same cycle cutoff.

A channel is **unusable** when the latest value is outside its physical bound, missing, or
the 15-minute window is a single repeated value (`std = 0` and `min = max`) and
`cycle_number >= 2`. A flat 5-minute window that the 15-minute window does not confirm is
**degraded**. The first cycle is not stuck: a one-pulse window also has standard deviation 0.

Physical bounds are impossible-reading limits, not health thresholds. An EGT of 800 °C can
be a real hot section. An EGT below 0 °C or above 1 200 °C cannot. The anomaly flags on
the fleet board still decide whether a reading inside the bounds is healthy.

| Channel | Bound | Moves `engine_trust` |
|---|---|---|
| `egt_c` | 0 .. 1 200 °C | yes |
| `vibration_mm_s` | 0 .. 80 mm/s | yes |
| `oil_pressure_psi` | 5 .. 100 psi | yes |
| `rpm` | 500 .. 22 000 rev/min | no |
| `core_temp_c` | 0 .. 1 000 °C | no |
| `fuel_flow_kg_h` | 100 .. 20 000 kg/h | no |

`engine_trust` is `UNUSABLE` when two supporting channels are unusable, `DEGRADED` when any
supporting channel is not trusted, otherwise `TRUSTED`. A missing trust row is `UNKNOWN`
on the removal plan and does not block.

Rolling windows that feed these grades are partitioned by `engine_id` and `lifecycle_id`
(`analytics/macros/rolling_features.sql`). A repair starts a new lifecycle. The new
lifecycle's 15-minute window must not contain the failed one.

## Stream health

**Stream Health** (`infrastructure/grafana/dashboards/stream-health.json`) reads
`rpt_stream_slo` and `rpt_dead_letter_reasons`.

| Family | Warn | Page |
|---|---|---|
| CDC (`clickhouse_raw`, `bronze_*` and `silver_*` except the HF queries below) | 5 000 records | 50 000 records |
| HF (`bronze_engine_sensor_frames`, `silver_engine_hf_features`, `clickhouse_hf_features`) | 2 000 records | 20 000 records |
| Any other query name | the HF budget | the HF budget |

A batch whose `batch_duration_ms` is 120 000 or more is `PAGE` even when
`kafka_lag_records` is NULL (Spark reported no newest offsets). NULL lag with a short
batch is `UNKNOWN`, not OK.

Dead-letter `error` sentences are charted as the codes in
`streaming/dead_letter_reasons.py`. `UNCLASSIFIED` means a blank sentence or one the
classifier does not know. A new decoder error shows up there until a prefix is added, in
the Python tuple and in `rpt_dead_letter_reasons.sql`, in the same order.

## What this is not

The removal action is not a work order. FAILURE still opens the simulator's maintenance
row the way it always has. The queue tells a planner which engines to look at before that
happens, and which numbers not to trust.
