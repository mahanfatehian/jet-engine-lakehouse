{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='(reason_code, kafka_topic)',
    )
}}

{#-
    Dead letters (raw_cdc_dead_letter) rolled up by the stable reason code in
    streaming/dead_letter_reasons.py. Prefixes are matched in that module's order.
    CDC and HF records share this table; kafka_topic tells them apart. Table, rebuilt
    every run. An empty dead-letter table yields an empty rollup.
-#}

with coded as (

    select
        kafka_topic,
        ingested_at,
        error,
        cast(multiIf(
            error = '' or isNull(error), 'UNCLASSIFIED',
            startsWith(error, 'more than ') and position(error, 'vibration or process channels') > 0,
                'TOO_MANY_CHANNELS',
            startsWith(error, 'malformed JSON envelope'), 'MALFORMED_ENVELOPE',
            startsWith(error, 'missing op'), 'MISSING_OP',
            startsWith(error, 'unsupported op'), 'UNSUPPORTED_OP',
            startsWith(error, 'both before and after are null'), 'MISSING_IMAGE',
            startsWith(error, 'missing before image'), 'MISSING_IMAGE',
            startsWith(error, 'missing after image'), 'MISSING_IMAGE',
            startsWith(error, 'missing or invalid source.ts_ms'), 'INVALID_TIMESTAMP',
            startsWith(error, 'missing or invalid ts_ms'), 'INVALID_TIMESTAMP',
            startsWith(error, 'negative source.lsn'), 'NEGATIVE_LSN',
            startsWith(error, 'null required field(s)'), 'NULL_REQUIRED',
            startsWith(error, 'invalid or out-of-range timestamp'), 'INVALID_TIMESTAMP',
            startsWith(error, 'negative value in unsigned field(s)'), 'UNSIGNED_VIOLATION',
            startsWith(error, 'null value'), 'NULL_VALUE',
            startsWith(error, 'value shorter than the 5-byte Confluent header'), 'SHORT_HEADER',
            startsWith(error, 'unknown magic byte'), 'BAD_MAGIC',
            startsWith(error, 'Avro body does not decode'), 'AVRO_DECODE',
            startsWith(error, 'null field(s)'), 'NULL_REQUIRED',
            startsWith(error, 'non-positive field(s)'), 'NON_POSITIVE',
            startsWith(error, 'frame_start_ts outside'), 'INVALID_TIMESTAMP',
            startsWith(error, 'missing vibration channel(s)'), 'MISSING_CHANNEL',
            startsWith(error, 'empty waveform'), 'EMPTY_WAVEFORM',
            startsWith(error, 'samples_f32le is not a whole number'), 'MISALIGNED_SAMPLES',
            'UNCLASSIFIED'
        ) as LowCardinality(String)) as reason_code
    from {{ source('engine_raw', 'raw_cdc_dead_letter') }}

)

select
    reason_code,
    kafka_topic,
    count() as letters,
    max(ingested_at) as last_ingested_at,
    argMax(error, ingested_at) as example_error,
    now64(3, 'UTC') as refreshed_at
from coded
group by reason_code, kafka_topic
