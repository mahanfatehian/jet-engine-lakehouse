{#
    Shop removal action, transcribed from data_science/removal_policy.py.
    tests/operator/test_removal_plan_contract.py fails if a literal or the age budget drifts.
#}

{% macro removal_action(status, stale, rul, band, age, trust) -%}
    {%- set horizon = positive_int_var('rul_failure_horizon_cycles') -%}
    multiIf(
        {{ status }} in ('FAILURE', 'MAINTENANCE_RESET'), 'NOT_IN_SERVICE',
        {{ stale }} = 1, 'HOLD_UNTRUSTED',
        isNull({{ rul }}), 'HOLD_UNTRUSTED',
        isNull({{ age }}) or {{ age }} < 0 or {{ age }} > 900.0, 'HOLD_UNTRUSTED',
        {{ trust }} = 'UNUSABLE', 'HOLD_UNTRUSTED',
        greatest({{ rul }}, 0) <= {{ horizon }} or {{ band }} = 'HIGH',
            if({{ trust }} = 'DEGRADED', 'PLAN_REMOVAL', 'REMOVE_NEXT_SLOT'),
        greatest({{ rul }}, 0) <= {{ horizon }} * 2 or {{ band }} = 'MEDIUM', 'PLAN_REMOVAL',
        'CONTINUE'
    )
{%- endmacro %}


{% macro removal_reason(status, stale, rul, band, age, trust) -%}
    {%- set horizon = positive_int_var('rul_failure_horizon_cycles') -%}
    multiIf(
        {{ status }} in ('FAILURE', 'MAINTENANCE_RESET'), 'ALREADY_DOWN',
        {{ stale }} = 1, 'STALE_TELEMETRY',
        isNull({{ rul }}), 'NO_PREDICTION',
        isNull({{ age }}) or {{ age }} < 0 or {{ age }} > 900.0, 'STALE_PREDICTION',
        {{ trust }} = 'UNUSABLE', 'SENSORS_UNUSABLE',
        greatest({{ rul }}, 0) <= {{ horizon }},
            if({{ trust }} = 'DEGRADED', 'SENSORS_DEGRADED', 'RUL_WITHIN_HORIZON'),
        {{ band }} = 'HIGH',
            if({{ trust }} = 'DEGRADED', 'SENSORS_DEGRADED', 'HIGH_RISK_BAND'),
        greatest({{ rul }}, 0) <= {{ horizon }} * 2, 'RUL_WITHIN_TWICE_HORIZON',
        {{ band }} = 'MEDIUM', 'MEDIUM_RISK_BAND',
        'OUTSIDE_PLANNING_WINDOW'
    )
{%- endmacro %}


{% macro removal_urgency(action) -%}
    multiIf(
        {{ action }} = 'REMOVE_NEXT_SLOT', 0,
        {{ action }} = 'PLAN_REMOVAL', 1,
        {{ action }} = 'HOLD_UNTRUSTED', 2,
        {{ action }} = 'CONTINUE', 3,
        {{ action }} = 'NOT_IN_SERVICE', 4,
        4
    )
{%- endmacro %}
