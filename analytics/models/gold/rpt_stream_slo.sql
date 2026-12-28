{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='query_name',
    )
}}

{#-
    Latest micro-batch of every streaming query, graded by streaming/lag_slo.py.
    HF queries and any unrecognised name use the stricter record budget. A batch
    that ran BATCH_PAGE_MS or longer is PAGE even when kafka_lag_records is NULL
    (Spark reported no newest offsets). Table, rebuilt every run.
-#}

with latest as (

    select
        query_name,
        argMax(kafka_lag_records, trigger_ts) as kafka_lag_records,
        argMax(batch_duration_ms, trigger_ts) as batch_duration_ms,
        max(trigger_ts) as last_trigger_ts
    from {{ source('engine_raw', 'ops_stream_progress') }}
    group by query_name

),

classified as (

    select
        query_name,
        kafka_lag_records,
        batch_duration_ms,
        last_trigger_ts,
        cast(multiIf(
            query_name in (
                'bronze_engine_sensor_frames',
                'silver_engine_hf_features',
                'clickhouse_hf_features'
            ), 'HF',
            query_name = 'clickhouse_raw'
                or startsWith(query_name, 'bronze_')
                or startsWith(query_name, 'silver_'), 'CDC',
            'OTHER'
        ) as LowCardinality(String)) as query_family
    from latest

),

budgeted as (

    select
        *,
        toUInt32(multiIf(query_family = 'CDC', 5000, 2000)) as warn_records,
        toUInt32(multiIf(query_family = 'CDC', 50000, 20000)) as page_records
    from classified

)

select
    query_name,
    query_family,
    kafka_lag_records,
    batch_duration_ms,
    last_trigger_ts,
    warn_records,
    page_records,
    cast(multiIf(
        batch_duration_ms >= 120000, 'PAGE',
        isNull(kafka_lag_records), 'UNKNOWN',
        kafka_lag_records >= page_records, 'PAGE',
        kafka_lag_records >= warn_records, 'WARN',
        'OK'
    ) as LowCardinality(String)) as lag_severity,
    now64(3, 'UTC') as refreshed_at
from budgeted
