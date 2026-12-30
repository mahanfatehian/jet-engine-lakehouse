{#
    Shop release transcribed from data_science/shop_release.py for the resource
    gates only. The prediction interval and a paging stream are not columns of
    this mart; decide_release applies them before the shop CSV is written.
    tests/operator/test_shop_release_contract.py fails if a literal or a slot
    boundary drifts from planning_slot.py and shop_release.py.
#}

{% macro planning_slot_sql(hours) -%}
    multiIf(
        isNull({{ hours }}) or {{ hours }} < 0, 'UNKNOWN',
        {{ hours }} <= 12, 'THIS_SHIFT',
        {{ hours }} <= 24, 'NEXT_DAY',
        {{ hours }} <= 168, 'THIS_WEEK',
        'LATER'
    )
{%- endmacro %}


{% macro parts_status_sql(slot, line_count, short_lines, longest_short_lead) -%}
    multiIf(
        {{ slot }} = 'UNKNOWN', 'NO_SLOT',
        coalesce({{ line_count }}, 0) = 0, 'NO_BOM',
        {{ short_lines }} = 0, 'READY',
        {{ slot }} = 'LATER', 'WAITING',
        {{ slot }} = 'THIS_SHIFT' and {{ longest_short_lead }} > 12, 'LATE',
        {{ slot }} = 'NEXT_DAY' and {{ longest_short_lead }} > 24, 'LATE',
        {{ slot }} = 'THIS_WEEK' and {{ longest_short_lead }} > 168, 'LATE',
        'WAITING'
    )
{%- endmacro %}


{% macro shop_release_action(removal_action, parts_status, spare_status, bay_status, slots_agree) -%}
    multiIf(
        {{ removal_action }} = 'NOT_IN_SERVICE', 'SKIP',
        {{ removal_action }} = 'HOLD_UNTRUSTED', 'HOLD',
        {{ removal_action }} = 'CONTINUE', 'WATCH',
        {{ slots_agree }} = 0 and {{ removal_action }} = 'REMOVE_NEXT_SLOT', 'HOLD',
        {{ slots_agree }} = 0, 'DEFER',
        {{ parts_status }} = 'NO_BOM', 'HOLD',
        {{ parts_status }} = 'NO_SLOT' or {{ bay_status }} = 'NO_SLOT', 'HOLD',
        {{ spare_status }} = 'SHORT', 'DEFER',
        {{ parts_status }} = 'LATE', 'DEFER',
        {{ parts_status }} = 'WAITING', 'DEFER',
        {{ bay_status }} = 'NOT_THIS_WEEK', 'DEFER',
        {{ bay_status }} = 'NO_BAY', 'DEFER',
        {{ removal_action }} = 'PLAN_REMOVAL', 'DEFER',
        {{ removal_action }} = 'REMOVE_NEXT_SLOT', 'RELEASE',
        'HOLD'
    )
{%- endmacro %}


{% macro shop_release_reason(removal_action, parts_status, spare_status, bay_status, slots_agree) -%}
    multiIf(
        {{ removal_action }} = 'NOT_IN_SERVICE', 'OFF_WING',
        {{ removal_action }} = 'HOLD_UNTRUSTED', 'HELD_BY_PLAN',
        {{ removal_action }} = 'CONTINUE', 'NOT_DUE',
        {{ slots_agree }} = 0, 'SLOT_DISAGREES',
        {{ parts_status }} = 'NO_BOM', 'NO_BOM',
        {{ parts_status }} = 'NO_SLOT' or {{ bay_status }} = 'NO_SLOT', 'NO_SLOT',
        {{ spare_status }} = 'SHORT', 'NO_SPARE',
        {{ parts_status }} = 'LATE', 'PARTS_LATE',
        {{ parts_status }} = 'WAITING', 'PARTS_WAITING',
        {{ bay_status }} = 'NOT_THIS_WEEK', 'NOT_THIS_WEEK',
        {{ bay_status }} = 'NO_BAY', 'NO_BAY',
        {{ removal_action }} = 'PLAN_REMOVAL', 'PLAN_NOT_DUE',
        {{ removal_action }} = 'REMOVE_NEXT_SLOT', 'RELEASED',
        'HELD_BY_PLAN'
    )
{%- endmacro %}


{% macro release_urgency(action) -%}
    multiIf(
        {{ action }} = 'RELEASE', 0,
        {{ action }} = 'HOLD', 1,
        {{ action }} = 'DEFER', 2,
        {{ action }} = 'WATCH', 3,
        {{ action }} = 'SKIP', 4,
        1
    )
{%- endmacro %}


{% macro slots_agree_sql(hours, cycles) -%}
    {#- Same slot test as data_science/slot_agreement.py. flight_hours_per_cycle defaults to 2. -#}
    {%- set rate = number_var('flight_hours_per_cycle') -%}
    if(
        isNull({{ hours }}) or isNull({{ cycles }}) or {{ hours }} < 0 or {{ cycles }} < 0,
        0,
        {{ planning_slot_sql(hours) }} = {{ planning_slot_sql('(' ~ cycles ~ ') * ' ~ rate) }}
    )
{%- endmacro %}
