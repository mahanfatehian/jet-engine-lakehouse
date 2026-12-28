{#
    Trust grades of the six pulse sensors, transcribed from data_science/sensor_trust.py
    (grade_latest_features / grade_engine). Bounds are sensor_bounds.SENSOR_BOUNDS.
    A change to either side fails tests/operator/test_sensor_trust_contract.py.
#}

{% macro channel_trust_reason(channel, low, high) -%}
    multiIf(
        isNull({{ channel }}), 'MISSING',
        {{ channel }} < {{ low }} or {{ channel }} > {{ high }}, 'OUT_OF_RANGE',
        cycle_number >= 2
            and {{ channel }}_std_15m = 0
            and {{ channel }}_min_15m = {{ channel }}_max_15m, 'STUCK',
        cycle_number >= 2
            and {{ channel }}_std_5m = 0
            and {{ channel }}_min_5m = {{ channel }}_max_5m, 'STUCK_RECENT',
        'OK'
    )
{%- endmacro %}


{% macro channel_trust_grade(channel, low, high) -%}
    multiIf(
        isNull({{ channel }}), 'UNUSABLE',
        {{ channel }} < {{ low }} or {{ channel }} > {{ high }}, 'UNUSABLE',
        cycle_number >= 2
            and {{ channel }}_std_15m = 0
            and {{ channel }}_min_15m = {{ channel }}_max_15m, 'UNUSABLE',
        cycle_number >= 2
            and {{ channel }}_std_5m = 0
            and {{ channel }}_min_5m = {{ channel }}_max_5m, 'DEGRADED',
        'TRUSTED'
    )
{%- endmacro %}


{% macro engine_trust_grade(egt, vibration, oil) -%}
    {#- two unusable supporting channels hold the engine; one bad channel degrades it -#}
    multiIf(
        ({{ egt }} = 'UNUSABLE') + ({{ vibration }} = 'UNUSABLE') + ({{ oil }} = 'UNUSABLE') >= 2,
        'UNUSABLE',
        {{ egt }} != 'TRUSTED' or {{ vibration }} != 'TRUSTED' or {{ oil }} != 'TRUSTED',
        'DEGRADED',
        'TRUSTED'
    )
{%- endmacro %}
