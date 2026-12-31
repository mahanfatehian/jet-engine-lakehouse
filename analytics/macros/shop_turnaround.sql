{#
    Shop induction transcribed from data_science/induction.py. The mart computes
    the route, the bay rating, the kit, the crew and the test cell. Preempting
    a bay and returning an engine to the wing are not columns here: those need
    an inducted flag and a test result the release mart does not store.
    tests/operator/test_turnaround_contract.py fails if a literal or a slot
    boundary drifts from induction.py and planning_slot.py.
#}

{% macro induction_action(release_action, workscope, transit_status, rating_status, crew_status, kit_status, cell_status) -%}
    multiIf(
        {{ release_action }} = 'SKIP', 'SKIP',
        {{ release_action }} = 'WATCH', 'WATCH',
        {{ release_action }} = 'HOLD', 'HOLD',
        {{ release_action }} = 'DEFER', 'DEFER',
        {{ workscope }} = 'UNSPECIFIED', 'HOLD',
        {{ transit_status }} = 'NO_SLOT' or {{ cell_status }} = 'NO_SLOT', 'HOLD',
        {{ transit_status }} = 'NOT_THIS_WEEK' or {{ cell_status }} = 'NOT_THIS_WEEK', 'DEFER',
        {{ transit_status }} = 'NO_ROUTE', 'HOLD',
        {{ transit_status }} = 'MISSES', 'DEFER',
        {{ rating_status }} = 'UNRATED', 'DEFER',
        {{ cell_status }} = 'OVERSHOOT', 'DEFER',
        {{ kit_status }} = 'NO_KIT', 'HOLD',
        {{ crew_status }} = 'NO_CREW', 'HOLD',
        {{ crew_status }} = 'EXPIRED', 'HOLD',
        {{ kit_status }} = 'SHORT', 'DEFER',
        {{ crew_status }} = 'UNQUALIFIED', 'DEFER',
        {{ cell_status }} = 'NO_CELL', 'DEFER',
        {{ release_action }} = 'RELEASE'
            and {{ transit_status }} = 'FITS'
            and {{ rating_status }} = 'RATED'
            and {{ kit_status }} = 'READY'
            and {{ crew_status }} = 'COVERED'
            and {{ cell_status }} = 'BOOKED', 'INDUCT',
        'HOLD'
    )
{%- endmacro %}


{% macro induction_reason(release_action, workscope, transit_status, rating_status, crew_status, kit_status, cell_status) -%}
    multiIf(
        {{ release_action }} = 'SKIP', 'OFF_WING',
        {{ release_action }} = 'WATCH', 'NOT_DUE',
        {{ release_action }} = 'HOLD', 'NOT_RELEASED',
        {{ release_action }} = 'DEFER', 'NOT_RELEASED',
        {{ workscope }} = 'UNSPECIFIED', 'UNSPECIFIED_SCOPE',
        {{ transit_status }} = 'NO_SLOT' or {{ cell_status }} = 'NO_SLOT', 'NO_SLOT',
        {{ transit_status }} = 'NOT_THIS_WEEK' or {{ cell_status }} = 'NOT_THIS_WEEK', 'NOT_THIS_WEEK',
        {{ transit_status }} = 'NO_ROUTE', 'NO_ROUTE',
        {{ transit_status }} = 'MISSES', 'TRANSIT_MISSES',
        {{ rating_status }} = 'UNRATED', 'BAY_UNRATED',
        {{ cell_status }} = 'OVERSHOOT', 'TURNAROUND_OVERSHOOT',
        {{ kit_status }} = 'NO_KIT', 'NO_KIT',
        {{ crew_status }} = 'NO_CREW', 'NO_CREW',
        {{ crew_status }} = 'EXPIRED', 'CREW_EXPIRED',
        {{ kit_status }} = 'SHORT', 'KIT_SHORT',
        {{ crew_status }} = 'UNQUALIFIED', 'CREW_UNQUALIFIED',
        {{ cell_status }} = 'NO_CELL', 'NO_CELL',
        {{ release_action }} = 'RELEASE'
            and {{ transit_status }} = 'FITS'
            and {{ rating_status }} = 'RATED'
            and {{ kit_status }} = 'READY'
            and {{ crew_status }} = 'COVERED'
            and {{ cell_status }} = 'BOOKED', 'INDUCTED',
        'NOT_RELEASED'
    )
{%- endmacro %}


{% macro induction_urgency(action) -%}
    multiIf(
        {{ action }} = 'INDUCT', 0,
        {{ action }} = 'HOLD', 1,
        {{ action }} = 'DEFER', 2,
        {{ action }} = 'WATCH', 3,
        {{ action }} = 'SKIP', 4,
        1
    )
{%- endmacro %}
