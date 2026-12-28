{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='engine_id',
    )
}}

{#-
    One row per engine: trust of the latest pulse of its current lifecycle.
    The grade is grade_latest_features in data_science/sensor_trust.py, applied to the
    5- and 15-minute windows already stored on int_sensor_rolling_features. A flat window
    before cycle 2 is not stuck (a single pulse also has standard deviation 0). Table,
    rebuilt every run. Rows are unique on engine_id, so readers may skip FINAL.
-#}

with current_lifecycles as (

    select engine_id, max(lifecycle_id) as lifecycle_id
    from {{ ref('int_engine_lifecycles') }} final
    group by engine_id

),

latest as (

    select *
    from {{ ref('int_sensor_rolling_features') }} final
    where is_deleted = 0
      and (engine_id, lifecycle_id) in (select engine_id, lifecycle_id from current_lifecycles)
    order by engine_id, event_ts desc, telemetry_id desc
    limit 1 by engine_id

),

graded as (

    select
        engine_id,
        lifecycle_id,
        telemetry_id,
        cycle_number,
        event_ts,
        cast({{ channel_trust_grade('egt_c', 0.0, 1200.0) }} as LowCardinality(String)) as egt_c_grade,
        cast({{ channel_trust_reason('egt_c', 0.0, 1200.0) }} as LowCardinality(String)) as egt_c_reason,
        cast({{ channel_trust_grade('vibration_mm_s', 0.0, 80.0) }} as LowCardinality(String)) as vibration_mm_s_grade,
        cast({{ channel_trust_reason('vibration_mm_s', 0.0, 80.0) }} as LowCardinality(String)) as vibration_mm_s_reason,
        cast({{ channel_trust_grade('oil_pressure_psi', 5.0, 100.0) }} as LowCardinality(String)) as oil_pressure_psi_grade,
        cast({{ channel_trust_reason('oil_pressure_psi', 5.0, 100.0) }} as LowCardinality(String)) as oil_pressure_psi_reason,
        cast({{ channel_trust_grade('rpm', 500.0, 22000.0) }} as LowCardinality(String)) as rpm_grade,
        cast({{ channel_trust_reason('rpm', 500.0, 22000.0) }} as LowCardinality(String)) as rpm_reason,
        cast({{ channel_trust_grade('core_temp_c', 0.0, 1000.0) }} as LowCardinality(String)) as core_temp_c_grade,
        cast({{ channel_trust_reason('core_temp_c', 0.0, 1000.0) }} as LowCardinality(String)) as core_temp_c_reason,
        cast({{ channel_trust_grade('fuel_flow_kg_h', 100.0, 20000.0) }} as LowCardinality(String)) as fuel_flow_kg_h_grade,
        cast({{ channel_trust_reason('fuel_flow_kg_h', 100.0, 20000.0) }} as LowCardinality(String)) as fuel_flow_kg_h_reason
    from latest

)

select
    engine_id,
    lifecycle_id,
    telemetry_id,
    cycle_number,
    event_ts,
    egt_c_grade,
    egt_c_reason,
    vibration_mm_s_grade,
    vibration_mm_s_reason,
    oil_pressure_psi_grade,
    oil_pressure_psi_reason,
    rpm_grade,
    rpm_reason,
    core_temp_c_grade,
    core_temp_c_reason,
    fuel_flow_kg_h_grade,
    fuel_flow_kg_h_reason,
    cast(
        {{ engine_trust_grade('egt_c_grade', 'vibration_mm_s_grade', 'oil_pressure_psi_grade') }}
        as LowCardinality(String)
    ) as engine_trust,
    toUInt8(
        (egt_c_grade = 'UNUSABLE')
        + (vibration_mm_s_grade = 'UNUSABLE')
        + (oil_pressure_psi_grade = 'UNUSABLE')
    ) as unusable_supporting,
    now64(3, 'UTC') as refreshed_at
from graded
