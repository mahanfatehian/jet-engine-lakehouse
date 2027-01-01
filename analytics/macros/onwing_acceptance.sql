{#
    On-wing dispatch transcribed from data_science/dispatch_release.py.
    The mart grades preservation, the hang, the idle run, idle oil, the LLP
    stamp and the logbook. The first-flight watch is not a column here: it
    starts after dispatch and needs a cycle clock this table does not store.
    tests/operator/test_onwing_contract.py fails if a literal, a band or the
    gate order drifts from the Python modules.
#}

{% macro preservation_status(returned, hours_since_test) -%}
    multiIf(
        {{ returned }} != 1, 'NOT_RETURNED',
        {{ hours_since_test }} is null, 'NO_CLOCK',
        {{ hours_since_test }} > 336, 'EXPIRED',
        'FRESH'
    )
{%- endmacro %}


{% macro install_status(returned, hung_serial, installed_tail, installed_station, claimed_spare, planned_tail, planned_station) -%}
    multiIf(
        {{ returned }} != 1, 'NOT_RETURNED',
        {{ hung_serial }} = '' and {{ installed_tail }} = '' and {{ installed_station }} = '', 'NOT_INSTALLED',
        {{ hung_serial }} != {{ claimed_spare }}, 'SERIAL_MISMATCH',
        {{ installed_station }} != {{ planned_station }}, 'STATION_MISMATCH',
        {{ installed_tail }} != {{ planned_tail }}, 'TAIL_MISMATCH',
        'HUNG'
    )
{%- endmacro %}


{% macro ground_status(install_status, workscope, hung_serial, run_serial, idle_egt_c) -%}
    multiIf(
        {{ install_status }} != 'HUNG', 'NOT_HUNG',
        {{ workscope }} not in ('FAN', 'HOT_SECTION', 'OIL_SYSTEM', 'FULL'), 'UNSPECIFIED',
        {{ run_serial }} = '' and {{ idle_egt_c }} is null, 'NO_RUN',
        {{ run_serial }} != {{ hung_serial }}, 'WRONG_SERIAL',
        {{ idle_egt_c }} is null, 'NO_RUN',
        {{ idle_egt_c }} < 250
            or ({{ workscope }} = 'FULL' and {{ idle_egt_c }} > 520)
            or ({{ workscope }} = 'HOT_SECTION' and {{ idle_egt_c }} > 560)
            or ({{ workscope }} in ('FAN', 'OIL_SYSTEM') and {{ idle_egt_c }} > 640), 'OUT_OF_BAND',
        'ACCEPTED'
    )
{%- endmacro %}


{% macro oil_status(ground_status, leak, chip, oil_pressure_psi) -%}
    multiIf(
        {{ ground_status }} != 'ACCEPTED', 'NOT_ACCEPTED',
        {{ leak }} = 1, 'LEAK',
        {{ chip }} = 1, 'CHIP',
        {{ leak }} is null or {{ chip }} is null or {{ oil_pressure_psi }} is null, 'NO_READING',
        {{ oil_pressure_psi }} < 20 or {{ oil_pressure_psi }} > 75, 'PRESSURE',
        'CLEAN'
    )
{%- endmacro %}


{% macro llp_status(returned, workscope, claimed_spare, stamp_serial, remaining_cycles, cycles_to_fly) -%}
    multiIf(
        {{ returned }} != 1, 'NOT_RETURNED',
        {{ workscope }} in ('FAN', 'OIL_SYSTEM'), 'NOT_REQUIRED',
        {{ workscope }} not in ('HOT_SECTION', 'FULL'), 'NO_STAMP',
        {{ stamp_serial }} != '' and {{ stamp_serial }} != {{ claimed_spare }}, 'SERIAL_MISMATCH',
        {{ stamp_serial }} = '' or {{ remaining_cycles }} is null, 'NO_STAMP',
        {{ remaining_cycles }} < {{ cycles_to_fly }}, 'SHORT',
        'COVERED'
    )
{%- endmacro %}


{% macro logbook_status(returned, has_crs, has_test, has_card, wrong_crs, wrong_test, wrong_card) -%}
    multiIf(
        {{ returned }} != 1, 'NOT_RETURNED',
        {{ has_crs }} = 1 and {{ has_test }} = 1 and {{ has_card }} = 1, 'COMPLETE',
        ({{ has_crs }} = 0 and {{ wrong_crs }} = 1)
            or ({{ has_test }} = 0 and {{ wrong_test }} = 1)
            or ({{ has_card }} = 0 and {{ wrong_card }} = 1), 'WRONG_SERIAL',
        'GAP'
    )
{%- endmacro %}


{% macro dispatch_reason(preservation_status, install_status, ground_status, oil_status, llp_status, logbook_status) -%}
    multiIf(
        {{ preservation_status }} = 'NOT_RETURNED', 'NOT_RETURNED',
        {{ preservation_status }} = 'NO_CLOCK', 'NO_CLOCK',
        {{ preservation_status }} = 'EXPIRED', 'PRESERVATION_EXPIRED',
        {{ install_status }} = 'NOT_INSTALLED', 'NOT_INSTALLED',
        {{ install_status }} = 'SERIAL_MISMATCH', 'SERIAL_MISMATCH',
        {{ install_status }} = 'STATION_MISMATCH', 'STATION_MISMATCH',
        {{ install_status }} = 'TAIL_MISMATCH', 'TAIL_MISMATCH',
        {{ ground_status }} = 'UNSPECIFIED', 'UNSPECIFIED_SCOPE',
        {{ ground_status }} = 'NO_RUN', 'NO_GROUND_RUN',
        {{ ground_status }} = 'WRONG_SERIAL', 'WRONG_SERIAL',
        {{ ground_status }} = 'OUT_OF_BAND', 'EGT_OUT_OF_BAND',
        {{ oil_status }} = 'NO_READING', 'NO_OIL_READING',
        {{ oil_status }} = 'LEAK', 'OIL_LEAK',
        {{ oil_status }} = 'CHIP', 'CHIP_LIGHT',
        {{ oil_status }} = 'PRESSURE', 'IDLE_OIL_PRESSURE',
        {{ llp_status }} = 'NO_STAMP', 'NO_LLP_STAMP',
        {{ llp_status }} = 'SERIAL_MISMATCH', 'LLP_SERIAL',
        {{ llp_status }} = 'SHORT', 'LLP_SHORT',
        {{ logbook_status }} = 'WRONG_SERIAL', 'LOGBOOK_WRONG_SERIAL',
        {{ logbook_status }} = 'GAP', 'LOGBOOK_GAP',
        {{ preservation_status }} = 'FRESH'
            and {{ install_status }} = 'HUNG'
            and {{ ground_status }} = 'ACCEPTED'
            and {{ oil_status }} = 'CLEAN'
            and {{ llp_status }} in ('COVERED', 'NOT_REQUIRED')
            and {{ logbook_status }} = 'COMPLETE', 'DISPATCHED',
        'NOT_RETURNED'
    )
{%- endmacro %}


{% macro dispatch_action(reason) -%}
    multiIf(
        {{ reason }} = 'DISPATCHED', 'DISPATCH',
        {{ reason }} = 'NOT_INSTALLED', 'DEFER',
        'HOLD'
    )
{%- endmacro %}


{% macro dispatch_urgency(action) -%}
    multiIf(
        {{ action }} = 'DISPATCH', 0,
        {{ action }} = 'HOLD', 1,
        {{ action }} = 'DEFER', 2,
        1
    )
{%- endmacro %}
