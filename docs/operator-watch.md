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

A dead-letter row is not put back on the topic. `streaming/replay_policy.py` puts every
code in `dead_letter_reasons.REASON_CODES` into one disposition: payload-contract
failures (`NULL_REQUIRED`, `MISSING_IMAGE`, `INVALID_TIMESTAMP`, and the rest of that
set) are `DROP`, decode failures (`AVRO_DECODE`, `MALFORMED_ENVELOPE`, `BAD_MAGIC`,
`SHORT_HEADER`, `TOO_MANY_CHANNELS`) are `POISON`, and `UNCLASSIFIED` is `QUARANTINE`.
Nothing the job emits today is `RETRY`. A code that is not in one of those sets is
refused, so a new decoder error cannot be replayed by default.

## Shop release

The removal plan says the number is due. `rpt_shop_release` says whether the shop can
take the engine. Grafana charts it on **Shop Release**
(`infrastructure/grafana/dashboards/shop-release.json`). The shop CSV
(`data_science/release_export.py`) uses the same release columns, most urgent first.
`release_urgency` in that file is rewritten from the action, so a stale rank cannot
sort a release behind a hold.

| `release_action` | Urgency | When |
|---|---|---|
| `RELEASE` | 0 | The removal is `REMOVE_NEXT_SLOT`, the interval sits inside the horizon, the stream is not paging, a spare serial was claimed, every parts line is on hand, and a bay in that slot was booked |
| `HOLD` | 1 | The number must not be used. The removal plan is already `HOLD_UNTRUSTED`, the stream is paging, the interval is wider than the horizon, the bill of materials is missing, or the slot is unknown |
| `DEFER` | 2 | The engine stays on wing. A plan rather than a next-slot pull, a short shelf, a parts lead that misses the slot, parts that can still arrive inside the slot, or no free bay |
| `WATCH` | 3 | `CONTINUE`. Not a shop job |
| `SKIP` | 4 | `NOT_IN_SERVICE`. Already off wing |

A hold is decided before a defer. An untrusted removal stays `HELD_BY_PLAN` even when the shelf is full. A paging stream stays `STREAM_PAGE` even when the interval is wide and the shelf is short. A wide interval stays `INTERVAL_TOO_WIDE` before anyone looks at the spare.

The mart applies the resource gates only. It does not see a prediction interval or a paging stream, and the Shop Release board does not chart those reasons. `decide_release` applies them, and that result is what the CSV writes.

### Shelf, parts, bay

Seeds `spare_units`, `shop_parts` and `shop_bays` are the shop the mart reads. Only `ON_SHELF` covers a removal. `LEASED` is already promised, `IN_SHOP` is the engine being repaired, `UNSERVICEABLE` covers nobody. Two engines of one family do not share a serial: the more urgent one (then the lower aged RUL, a missing RUL last, then the engine id) takes the lowest serial.

A parts line already on hand ignores its lead. A short line is `WAITING` when the lead fits the planning slot and `LATE` when it does not. The boundaries are the planning slot's, inclusive: 12 hours this shift, 24 the next day, 168 this week. An empty bill is `NO_BOM`, not ready. `LATER` has no finite budget, so a short line is waiting rather than late. `UNKNOWN` is `NO_SLOT`.

A bay is open for one slot and, in the seed, one model. `bay_id` is unique. A this-shift removal cannot take a bay that opens tomorrow. `LATER` is `NOT_THIS_WEEK`, which is not the same sentence as a full shop. An engine that already holds a bay keeps it.

### One clock

`predicted_rul_hours` is cycles times `FLIGHT_HOURS_PER_CYCLE` (default 2). `data_science/slot_agreement.py` and `slots_agree` on `rpt_shop_release` both refuse a row whose hour slot and cycle slot differ. 10 hours and 25 cycles is that row: 25 cycles at 2 hours each is 50 hours, this week, not this shift. A missing clock disagrees. The release holds a next-slot pull (`SLOT_DISAGREES`) and defers a plan. It does not book the bay the hour column named.

### Interval

`data_science/rul_interval.py` reads the pessimistic bound, the point, and the optimistic bound in cycles. `INSIDE` means the optimistic bound is still within the failure horizon, and it is the only support that may release. `OUTSIDE` means the pessimistic bound is already beyond the horizon, including when the interval is wide. `TOO_WIDE` is an interval that still touches the horizon and is wider than it; that holds the release. `CROSSES` defers it. A missing interval does not block: the caller has no bounds. The prediction table does not store bounds yet, so the mart cannot apply this gate.

## What this is not

The removal action is not a work order, and neither is the release or the induction. FAILURE still opens the simulator's maintenance
row the way it always has. INDUCT means the gates above passed. The queue tells a planner which engines to look at before that
happens, which numbers not to trust, which of the due engines the shelf can actually take, and which of those the shop can
put on a stand today.

## Shop turnaround

A release is permission to pull. `rpt_shop_turnaround` says whether the shop can induct the engine. Grafana charts it on **Shop Turnaround**
(`infrastructure/grafana/dashboards/shop-turnaround.json`). The induction CSV
(`data_science/induction_export.py`) uses the same induction columns, most urgent first.
`induction_urgency` in that file is rewritten from the action.

| `induction_action` | Urgency | When |
|---|---|---|
| `INDUCT` | 0 | The release is `RELEASE`, the workscope is named, the route fits, the bay is rated for that workscope, the turnaround fits, the kit is on the crib, a current crew card was assigned, and a test cell was booked |
| `HOLD` | 1 | The job must not start. The release is already a hold, the workscope was not named, the slot or the route is missing, the kit bill is missing, or the crew roster is empty or expired |
| `DEFER` | 2 | The engine stays put. The release was a defer, the drive misses the slot, the bay is not rated, the turnaround overshoots, the kit is short, nobody is qualified, or no cell is free |
| `WATCH` | 3 | The release is `WATCH`. Not a shop job |
| `SKIP` | 4 | The release is `SKIP`. Already off wing |

An earlier gate wins, even when a later one would have been a hold. An engine with no route is `NO_ROUTE`, not `CREW_EXPIRED`. Among the crib and the crew, a hold beats a defer: an expired card is the reason before a short kit.

The mart does not preempt a bay and it does not return an engine to the wing. Those two decisions are not columns a board can chart yet.

### Route, workscope, rating

`shop_jobs` names the station and the workscope. No row is `UNSPECIFIED`, and that holds. The workscope is the supporting channel in `data_science/workscope.py`: vibration is `FAN`, EGT is `HOT_SECTION`, oil pressure is `OIL_SYSTEM`, and two or more are `FULL`. `FULL` is 36 bay hours and 4 test hours. That is not 8 + 18 + 6, and it is not 2 + 3 + 2.

`shop_transit` is the drive. The budgets are the planning slot's, inclusive: 12, 24 and 168. A station that is not on the table is `NO_ROUTE`. `LATER` is `NOT_THIS_WEEK`. `UNKNOWN` is `NO_SLOT`.

`shop_bay_ratings` is the tooling, not the model. A bay rated for the three modules is not rated for `FULL`, and a bay rated `FULL` is not rated for a module. `BAY_UNRATED` defers.

### Kit, crew, cell

A kit is not a rotable line. `shop_kits` is consumed one induction at a time, most urgent first, and only by a release the route, the rating and the turnaround would still allow. A fan kit does not cover a hot section. No line for the workscope is `NO_KIT` (a hold). A line with nothing on the shelf is `KIT_SHORT` (a defer).

`shop_crew` is one card per person, for one model and one workscope. The card has to have at least the standard hours left. Ten hours against an 18-hour hot section is `CREW_EXPIRED`, a hold, and the person is not assigned. A card for `FULL` does not sign a fan. The lowest person id wins. A second engine, once that person is taken, is `NO_CREW`.

The turnaround is transit plus standard hours plus test hours. Strictly longer than the slot is `TURNAROUND_OVERSHOOT`, and that engine does not take a cell. `shop_test_cells` then books the lowest free cell for the slot and the model. An engine already in a cell keeps it when the hours fit.

### What is still not a work order

`data_science/preempt.py` lets a this-shift removal inside 25 cycles take a bay a plan is sitting on. It will not move an engine that is already inducted, and it will not take a second bay when it already has one. `data_science/return_to_service.py` returns the engine only when it was inducted, the test cell passed the inducted serial, and the serial on the wing is the spare the release claimed. A pass on a different serial is `SERIAL_MISMATCH`. A failed test of the right serial is `TEST_FAILED`. Neither of those is a column of `rpt_shop_turnaround`.

## On-wing acceptance

A return puts a serial on the wing. `rpt_onwing_acceptance` says whether that serial may leave. Grafana charts it on **On-Wing Acceptance** (`infrastructure/grafana/dashboards/onwing-acceptance.json`). The dispatch CSV (`data_science/dispatch_export.py`) uses the same dispatch columns, most urgent first. `dispatch_urgency` in that file is rewritten from the action.

| `dispatch_action` | Urgency | When |
|---|---|---|
| `DISPATCH` | 0 | Preservation is fresh, the claimed spare is hung on the planned tail at the planned station, the idle run is inside the workscope band, idle oil is clean, the LLP stamp covers the cycles still to fly (or the workscope does not open one), and the three logbook pages name that serial |
| `HOLD` | 1 | The aircraft must not leave. Every failing gate except a missing hang |
| `DEFER` | 2 | `NOT_INSTALLED` only. The engine returned, the clock is still fresh, and nobody has hung it |

An earlier gate wins. A sit of 400 hours is `PRESERVATION_EXPIRED` even when the book is already complete. A leak is `OIL_LEAK` before a short stamp and before a missing page.

### Clock, hang, idle

`data_science/preservation.py` starts the clock at the passing test. 336 hours is still fresh. The next hour is not. A missing hour count is `NO_CLOCK`, not a long sit. An engine that was not returned is `NOT_RETURNED`, and that is not an expired preservation.

The hang is the claimed spare, the planned station, then the planned tail, in that order. An empty form is `NOT_INSTALLED`. A wrong serial is `SERIAL_MISMATCH` even when the station and the tail are also wrong. A right serial at the wrong station is `STATION_MISMATCH`. A right serial at the right station on the wrong tail is `TAIL_MISMATCH`.

Idle EGT is 250 °C through a workscope ceiling. A fan and an oil system share 640. A hot section is 560. A full engine is 520, and 520 is not the hot-section ceiling and not the fan ceiling. Above the ceiling and still inside the physical EGT bound is `EGT_OUT_OF_BAND`. No run is `NO_GROUND_RUN`. A run of another serial is `WRONG_SERIAL`. An unnamed workscope is `UNSPECIFIED_SCOPE`, and the temperature is not read.

Idle oil sits inside the physical oil bound: 20 psi through 75 psi. A leak holds before a chip light, and a chip light holds before the number (`OIL_LEAK`, then `CHIP_LIGHT`, then `IDLE_OIL_PRESSURE`). A missing flag or a missing pressure is `NO_OIL_READING`. The gauges are not the reason when the ground run was not accepted.

### Life and the book

A fan and an oil system do not need a new LLP stamp. A hot section and a full engine do. No stamp is `NO_LLP_STAMP`. A stamp for another serial is `LLP_SERIAL`. Remaining cycles below the cycles still to fly is `LLP_SHORT`. Equality is enough. The life the engine arrived with is not a column.

The book needs `CRS`, `TEST_SHEET` and `WORKSCOPE_CARD` on the claimed spare. A missing page nobody filed is `LOGBOOK_GAP`. A missing page that was filed for another serial is `LOGBOOK_WRONG_SERIAL`. A second copy does not count twice. `DISPATCHED` is the reason only when every gate above passed.

### What the board does not close

`data_science/onwing_watch.py` starts after dispatch. The window is the first 10 cycles and 25 hours, whichever ends first, and both boundaries are still inside. An exceedance inside the window recalls the engine. That recall is not a removal: it does not open `REMOVE_NEXT_SLOT`, and the removal plan is still the aged RUL. A failed borescope or debris check is dirty. Two clean checks after the window are late. An unsigned check after the window is overdue. The mart does not close the watch, and the On-Wing Acceptance board does not chart it.

