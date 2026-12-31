{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='(induction_urgency, engine_id)',
    )
}}

{#-
    One row per engine on rpt_shop_release, plus the route, the workscope, the
    bay rating, the kit, the crew and the test cell. Scarce claims (kit, crew,
    cell) run only for a RELEASE the earlier gates would still induct, so a
    missed route does not take the last card. A person_id in shop_crew is
    unique; the rank join matches crew_rating.assign_crew for that seed.
    Table, rebuilt every run.
-#}

with plan as (

    select
        engine_id,
        engine_model,
        release_action,
        release_reason,
        release_urgency,
        planning_slot,
        predicted_rul_cycles_adjusted,
        claimed_serial,
        bay_id
    from {{ ref('rpt_shop_release') }} final

),

scoped as (

    select
        plan.engine_id as engine_id,
        plan.engine_model as engine_model,
        plan.release_action as release_action,
        plan.release_reason as release_reason,
        plan.release_urgency as release_urgency,
        plan.planning_slot as planning_slot,
        plan.predicted_rul_cycles_adjusted as predicted_rul_cycles_adjusted,
        plan.claimed_serial as claimed_serial,
        plan.bay_id as bay_id,
        cast(ifNull(jobs.station, '') as String) as station,
        cast(if(
            jobs.workscope in ('FAN', 'HOT_SECTION', 'OIL_SYSTEM', 'FULL'),
            jobs.workscope,
            'UNSPECIFIED'
        ) as LowCardinality(String)) as workscope
    from plan
    left join {{ ref('shop_jobs') }} as jobs on jobs.engine_id = plan.engine_id

),

routed as (

    select
        scoped.*,
        cast(transit.transit_hours as Nullable(Float64)) as transit_hours,
        cast(standards.standard_hours as Nullable(Float64)) as standard_hours,
        cast(standards.test_hours as Nullable(Float64)) as test_hours,
        bay_rated.workscope is not null as bay_is_rated
    from scoped
    left join {{ ref('shop_transit') }} as transit on transit.station = scoped.station
    left join {{ ref('shop_work_standards') }} as standards on standards.workscope = scoped.workscope
    left join {{ ref('shop_bay_ratings') }} as bay_rated
        on bay_rated.bay_id = scoped.bay_id
        and bay_rated.workscope = scoped.workscope

),

prepared as (

    select
        *,
        cast(multiIf(
            planning_slot = 'UNKNOWN', 'NO_SLOT',
            planning_slot = 'LATER', 'NOT_THIS_WEEK',
            station = '' or transit_hours is null, 'NO_ROUTE',
            planning_slot = 'THIS_SHIFT' and transit_hours > 12, 'MISSES',
            planning_slot = 'NEXT_DAY' and transit_hours > 24, 'MISSES',
            planning_slot = 'THIS_WEEK' and transit_hours > 168, 'MISSES',
            'FITS'
        ) as LowCardinality(String)) as transit_status,
        cast(multiIf(
            workscope = 'UNSPECIFIED', 'UNSPECIFIED',
            bay_id != '' and bay_is_rated, 'RATED',
            'UNRATED'
        ) as LowCardinality(String)) as rating_status,
        cast(multiIf(
            workscope = 'UNSPECIFIED' or transit_hours is null or standard_hours is null or test_hours is null, 0,
            planning_slot = 'THIS_SHIFT' and transit_hours + standard_hours + test_hours > 12, 1,
            planning_slot = 'NEXT_DAY' and transit_hours + standard_hours + test_hours > 24, 1,
            planning_slot = 'THIS_WEEK' and transit_hours + standard_hours + test_hours > 168, 1,
            0
        ) as UInt8) as overshoot
    from routed

),

candidates as (

    select *
    from prepared
    where release_action = 'RELEASE'
        and workscope != 'UNSPECIFIED'
        and transit_status = 'FITS'
        and rating_status = 'RATED'
        and overshoot = 0

),

kit_supply as (

    select
        engine_model,
        workscope,
        count() as line_count,
        min(intDiv(on_hand, quantity)) as kits_available
    from {{ ref('shop_kits') }}
    group by engine_model, workscope

),

kit_queue as (

    select
        engine_id,
        engine_model,
        workscope,
        row_number() over (
            partition by engine_model, workscope
            order by release_urgency, isNull(predicted_rul_cycles_adjusted), predicted_rul_cycles_adjusted, engine_id
        ) as kit_rank
    from candidates

),

crew_size as (

    select count() as card_count from {{ ref('shop_crew') }}

),

qualified_crew as (

    select
        crew.person_id as person_id,
        crew.engine_model as engine_model,
        crew.workscope as workscope,
        row_number() over (
            partition by crew.engine_model, crew.workscope
            order by crew.person_id
        ) as crew_rank
    from {{ ref('shop_crew') }} as crew
    inner join {{ ref('shop_work_standards') }} as standards
        on standards.workscope = crew.workscope
    where crew.hours_remaining >= standards.standard_hours

),

qualified_count as (

    select engine_model, workscope, count() as qualified
    from qualified_crew
    group by engine_model, workscope

),

expired_crew as (

    select crew.engine_model as engine_model, crew.workscope as workscope
    from {{ ref('shop_crew') }} as crew
    inner join {{ ref('shop_work_standards') }} as standards
        on standards.workscope = crew.workscope
    where crew.hours_remaining < standards.standard_hours
    group by crew.engine_model, crew.workscope

),

crew_queue as (

    select
        engine_id,
        engine_model,
        workscope,
        row_number() over (
            partition by engine_model, workscope
            order by release_urgency, isNull(predicted_rul_cycles_adjusted), predicted_rul_cycles_adjusted, engine_id
        ) as crew_rank
    from candidates

),

free_cells as (

    select
        cell_id,
        planning_slot,
        engine_model,
        row_number() over (partition by planning_slot, engine_model order by cell_id) as cell_rank
    from {{ ref('shop_test_cells') }}
    where booked_engine_id = ''

),

held_cells as (

    select
        booked_engine_id as engine_id,
        cell_id,
        planning_slot,
        engine_model
    from {{ ref('shop_test_cells') }}
    where booked_engine_id != ''

),

cell_queue as (

    select
        candidates.engine_id as engine_id,
        candidates.planning_slot as planning_slot,
        candidates.engine_model as engine_model,
        row_number() over (
            partition by candidates.planning_slot, candidates.engine_model
            order by candidates.release_urgency,
                isNull(candidates.predicted_rul_cycles_adjusted),
                candidates.predicted_rul_cycles_adjusted,
                candidates.engine_id
        ) as cell_rank
    from candidates
    left join held_cells
        on held_cells.engine_id = candidates.engine_id
        and held_cells.planning_slot = candidates.planning_slot
        and held_cells.engine_model = candidates.engine_model
    where held_cells.cell_id is null

),

joined as (

    select
        prepared.engine_id as engine_id,
        prepared.engine_model as engine_model,
        prepared.release_action as release_action,
        prepared.release_reason as release_reason,
        prepared.release_urgency as release_urgency,
        prepared.planning_slot as planning_slot,
        prepared.predicted_rul_cycles_adjusted as predicted_rul_cycles_adjusted,
        prepared.claimed_serial as claimed_serial,
        prepared.station as station,
        prepared.workscope as workscope,
        prepared.transit_hours as transit_hours,
        prepared.transit_status as transit_status,
        prepared.standard_hours as standard_hours,
        prepared.test_hours as test_hours,
        prepared.rating_status as rating_status,
        prepared.bay_id as bay_id,
        prepared.overshoot as overshoot,
        cast(multiIf(
            prepared.workscope = 'UNSPECIFIED', 'UNSPECIFIED',
            kit_supply.line_count is null or kit_supply.line_count = 0, 'NO_KIT',
            kit_queue.kit_rank > 0 and kit_queue.kit_rank <= kit_supply.kits_available, 'READY',
            kit_queue.kit_rank > 0, 'SHORT',
            kit_supply.kits_available >= 1, 'READY',
            'SHORT'
        ) as LowCardinality(String)) as kit_status,
        cast(multiIf(
            prepared.workscope = 'UNSPECIFIED', 'UNSPECIFIED',
            crew_size.card_count = 0, 'NO_CREW',
            crew_assigned.person_id is not null, 'COVERED',
            crew_queue.crew_rank > 0 and qualified_count.qualified > 0, 'NO_CREW',
            crew_queue.crew_rank > 0 and expired_crew.workscope is not null, 'EXPIRED',
            crew_queue.crew_rank > 0, 'UNQUALIFIED',
            qualified_count.qualified > 0, 'COVERED',
            expired_crew.workscope is not null, 'EXPIRED',
            'UNQUALIFIED'
        ) as LowCardinality(String)) as crew_status,
        cast(ifNull(crew_assigned.person_id, '') as String) as person_id,
        cast(ifNull(held_cells.cell_id, ifNull(cell_assigned.cell_id, '')) as String) as cell_id,
        held_cells.cell_id is not null or cell_assigned.cell_id is not null as cell_booked
    from prepared
    cross join crew_size
    left join kit_supply
        on kit_supply.engine_model = prepared.engine_model
        and kit_supply.workscope = prepared.workscope
    left join kit_queue on kit_queue.engine_id = prepared.engine_id
    left join qualified_count
        on qualified_count.engine_model = prepared.engine_model
        and qualified_count.workscope = prepared.workscope
    left join expired_crew
        on expired_crew.engine_model = prepared.engine_model
        and expired_crew.workscope = prepared.workscope
    left join crew_queue on crew_queue.engine_id = prepared.engine_id
    left join qualified_crew as crew_assigned
        on crew_assigned.engine_model = prepared.engine_model
        and crew_assigned.workscope = prepared.workscope
        and crew_assigned.crew_rank = crew_queue.crew_rank
    left join held_cells
        on held_cells.engine_id = prepared.engine_id
        and held_cells.planning_slot = prepared.planning_slot
        and held_cells.engine_model = prepared.engine_model
    left join cell_queue on cell_queue.engine_id = prepared.engine_id
    left join free_cells as cell_assigned
        on cell_assigned.planning_slot = cell_queue.planning_slot
        and cell_assigned.engine_model = cell_queue.engine_model
        and cell_assigned.cell_rank = cell_queue.cell_rank

),

stated as (

    select
        *,
        cast(multiIf(
            workscope = 'UNSPECIFIED', 'UNSPECIFIED',
            planning_slot = 'UNKNOWN', 'NO_SLOT',
            planning_slot = 'LATER', 'NOT_THIS_WEEK',
            overshoot = 1, 'OVERSHOOT',
            cell_booked, 'BOOKED',
            'NO_CELL'
        ) as LowCardinality(String)) as cell_status
    from joined

),

decided as (

    select
        *,
        cast({{ induction_action(
            'release_action', 'workscope', 'transit_status', 'rating_status', 'crew_status', 'kit_status', 'cell_status'
        ) }} as LowCardinality(String)) as induction_action,
        cast({{ induction_reason(
            'release_action', 'workscope', 'transit_status', 'rating_status', 'crew_status', 'kit_status', 'cell_status'
        ) }} as LowCardinality(String)) as induction_reason
    from stated

)

select
    engine_id,
    engine_model,
    release_action,
    release_reason,
    release_urgency,
    planning_slot,
    predicted_rul_cycles_adjusted,
    claimed_serial,
    station,
    workscope,
    transit_hours,
    transit_status,
    standard_hours,
    test_hours,
    rating_status,
    bay_id,
    crew_status,
    person_id,
    kit_status,
    cell_status,
    cell_id,
    induction_action,
    induction_reason,
    cast({{ induction_urgency('induction_action') }} as UInt8) as induction_urgency,
    now64(3, 'UTC') as refreshed_at
from decided
