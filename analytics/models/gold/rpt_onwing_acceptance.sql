{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='(dispatch_urgency, engine_id)',
    )
}}

{#
    One row per engine on onwing_returns. Scarce shop resources are not
    claimed again here: the spare was already claimed at release. A missing
    install, run, oil, stamp or page is an empty join, not a default pass.
    Table, rebuilt every run. The watch is not on this table.
#}

with returns as (

    select
        engine_id,
        engine_model,
        cast(returned as UInt8) as returned,
        cast(hours_since_test as Nullable(Float64)) as hours_since_test,
        claimed_spare,
        planned_tail,
        planned_station,
        workscope,
        cast(cycles_to_fly as Int32) as cycles_to_fly
    from {{ ref('onwing_returns') }}

),

joined as (

    select
        returns.engine_id as engine_id,
        returns.engine_model as engine_model,
        returns.returned as returned,
        returns.hours_since_test as hours_since_test,
        returns.claimed_spare as claimed_spare,
        returns.planned_tail as planned_tail,
        returns.planned_station as planned_station,
        returns.workscope as workscope,
        returns.cycles_to_fly as cycles_to_fly,
        ifNull(installs.hung_serial, '') as hung_serial,
        ifNull(installs.installed_tail, '') as installed_tail,
        ifNull(installs.installed_station, '') as installed_station,
        ifNull(runs.run_serial, '') as run_serial,
        cast(runs.idle_egt_c as Nullable(Float64)) as idle_egt_c,
        cast(oil.oil_pressure_psi as Nullable(Float64)) as oil_pressure_psi,
        cast(oil.leak as Nullable(UInt8)) as leak,
        cast(oil.chip as Nullable(UInt8)) as chip,
        ifNull(llp.stamp_serial, '') as stamp_serial,
        cast(llp.remaining_cycles as Nullable(Int32)) as remaining_cycles
    from returns
    left join {{ ref('onwing_installs') }} as installs on installs.engine_id = returns.engine_id
    left join {{ ref('onwing_ground_runs') }} as runs on runs.engine_id = returns.engine_id
    left join {{ ref('onwing_idle_oil') }} as oil on oil.engine_id = returns.engine_id
    left join {{ ref('onwing_llp') }} as llp on llp.engine_id = returns.engine_id

),

logbook_flags as (

    select
        returns.engine_id as engine_id,
        toUInt8(countIf(pages.serial = returns.claimed_spare and pages.page_kind = 'CRS') > 0) as has_crs,
        toUInt8(countIf(pages.serial = returns.claimed_spare and pages.page_kind = 'TEST_SHEET') > 0) as has_test,
        toUInt8(countIf(pages.serial = returns.claimed_spare and pages.page_kind = 'WORKSCOPE_CARD') > 0) as has_card,
        toUInt8(countIf(pages.serial != returns.claimed_spare and pages.page_kind = 'CRS') > 0) as wrong_crs,
        toUInt8(countIf(pages.serial != returns.claimed_spare and pages.page_kind = 'TEST_SHEET') > 0) as wrong_test,
        toUInt8(countIf(pages.serial != returns.claimed_spare and pages.page_kind = 'WORKSCOPE_CARD') > 0) as wrong_card
    from returns
    left join {{ ref('onwing_logbook') }} as pages on pages.engine_id = returns.engine_id
    group by returns.engine_id, returns.claimed_spare

),

graded as (

    select
        joined.*,
        cast({{ preservation_status('returned', 'hours_since_test') }} as LowCardinality(String)) as preservation_status,
        cast({{ install_status(
            'returned', 'hung_serial', 'installed_tail', 'installed_station', 'claimed_spare', 'planned_tail', 'planned_station'
        ) }} as LowCardinality(String)) as install_status
    from joined

),

with_run as (

    select
        graded.*,
        cast({{ ground_status(
            'install_status', 'workscope', 'hung_serial', 'run_serial', 'idle_egt_c'
        ) }} as LowCardinality(String)) as ground_status
    from graded

),

with_oil as (

    select
        with_run.*,
        cast({{ oil_status('ground_status', 'leak', 'chip', 'oil_pressure_psi') }} as LowCardinality(String)) as oil_status,
        cast({{ llp_status(
            'returned', 'workscope', 'claimed_spare', 'stamp_serial', 'remaining_cycles', 'cycles_to_fly'
        ) }} as LowCardinality(String)) as llp_status,
        cast({{ logbook_status(
            'returned', 'has_crs', 'has_test', 'has_card', 'wrong_crs', 'wrong_test', 'wrong_card'
        ) }} as LowCardinality(String)) as logbook_status
    from with_run
    inner join logbook_flags on logbook_flags.engine_id = with_run.engine_id

),

decided as (

    select
        *,
        cast({{ dispatch_reason(
            'preservation_status', 'install_status', 'ground_status', 'oil_status', 'llp_status', 'logbook_status'
        ) }} as LowCardinality(String)) as dispatch_reason
    from with_oil

),

acted as (

    select
        *,
        cast({{ dispatch_action('dispatch_reason') }} as LowCardinality(String)) as dispatch_action
    from decided

)

select
    engine_id,
    engine_model,
    returned,
    hours_since_test,
    claimed_spare,
    planned_tail,
    planned_station,
    cast(workscope as LowCardinality(String)) as workscope,
    cycles_to_fly,
    preservation_status,
    hung_serial,
    installed_tail,
    installed_station,
    install_status,
    run_serial,
    idle_egt_c,
    ground_status,
    oil_pressure_psi,
    leak,
    chip,
    oil_status,
    stamp_serial,
    remaining_cycles,
    llp_status,
    logbook_status,
    dispatch_action,
    dispatch_reason,
    cast({{ dispatch_urgency('dispatch_action') }} as UInt8) as dispatch_urgency,
    now64(3, 'UTC') as refreshed_at
from acted
