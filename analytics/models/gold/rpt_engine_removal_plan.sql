{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='(removal_urgency, engine_id)',
    )
}}

{#-
    One row per engine on the fleet board: the shop action from removal_policy.plan_removal.
    Sensor trust comes from int_latest_sensor_trust; a missing trust row is UNKNOWN and does
    not block. prediction age above 900 seconds (removal_policy.DEFAULT_MAX_PREDICTION_AGE_SECONDS)
    holds the decision. removal_urgency orders the queue (0 is the next slot). Table, rebuilt
    every run.
-#}

{%- set horizon = positive_int_var('rul_failure_horizon_cycles') -%}

with board as (

    select
        engine_id,
        engine_model,
        operational_status,
        current_cycle,
        is_telemetry_stale,
        predicted_rul_cycles_adjusted,
        predicted_rul_hours_adjusted,
        risk_band_adjusted,
        prediction_age_seconds
    from {{ ref('fct_engine_health_status') }} final

),

trust as (

    select engine_id, engine_trust
    from {{ ref('int_latest_sensor_trust') }} final

),

joined as (

    select
        board.engine_id as engine_id,
        board.engine_model as engine_model,
        board.operational_status as operational_status,
        board.current_cycle as current_cycle,
        board.is_telemetry_stale as is_telemetry_stale,
        board.predicted_rul_cycles_adjusted as predicted_rul_cycles_adjusted,
        board.predicted_rul_hours_adjusted as predicted_rul_hours_adjusted,
        board.risk_band_adjusted as risk_band_adjusted,
        board.prediction_age_seconds as prediction_age_seconds,
        cast(coalesce(trust.engine_trust, 'UNKNOWN') as LowCardinality(String)) as sensor_trust
    from board
    left join trust using (engine_id)

),

decided as (

    select
        *,
        cast({{ removal_action(
            'operational_status',
            'is_telemetry_stale',
            'predicted_rul_cycles_adjusted',
            'risk_band_adjusted',
            'prediction_age_seconds',
            'sensor_trust'
        ) }} as LowCardinality(String)) as removal_action,
        cast({{ removal_reason(
            'operational_status',
            'is_telemetry_stale',
            'predicted_rul_cycles_adjusted',
            'risk_band_adjusted',
            'prediction_age_seconds',
            'sensor_trust'
        ) }} as LowCardinality(String)) as removal_reason
    from joined

)

select
    engine_id,
    engine_model,
    operational_status,
    current_cycle,
    is_telemetry_stale,
    predicted_rul_cycles_adjusted,
    predicted_rul_hours_adjusted,
    risk_band_adjusted,
    prediction_age_seconds,
    sensor_trust,
    removal_action,
    removal_reason,
    cast({{ removal_urgency('removal_action') }} as UInt8) as removal_urgency,
    toUInt32({{ horizon }}) as horizon_cycles,
    now64(3, 'UTC') as refreshed_at
from decided
