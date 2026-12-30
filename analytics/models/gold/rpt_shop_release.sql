{{
    config(
        materialized='table',
        engine='ReplacingMergeTree',
        order_by='(release_urgency, engine_id)',
    )
}}

{#-
    One row per engine on the removal plan, plus the spare, the bill of materials
    and the bay. Bay ids in shop_bays are unique and each bay takes one model, so
    the rank join matches bay_calendar.book_bays. A missing parts seed row is
    NO_BOM, not ready. Table, rebuilt every run.
-#}

with plan as (

    select
        engine_id,
        engine_model,
        removal_action,
        removal_reason,
        removal_urgency,
        predicted_rul_cycles_adjusted,
        predicted_rul_hours_adjusted,
        cast({{ planning_slot_sql('predicted_rul_hours_adjusted') }} as LowCardinality(String)) as planning_slot
    from {{ ref('rpt_engine_removal_plan') }} final

),

on_shelf as (

    select
        serial,
        engine_model,
        row_number() over (partition by engine_model order by serial) as spare_rank
    from {{ ref('spare_units') }}
    where spare_state = 'ON_SHELF'

),

spare_queue as (

    select
        engine_id,
        engine_model,
        row_number() over (
            partition by engine_model
            order by removal_urgency, isNull(predicted_rul_cycles_adjusted), predicted_rul_cycles_adjusted, engine_id
        ) as claim_rank
    from plan
    where removal_action in ('REMOVE_NEXT_SLOT', 'PLAN_REMOVAL')

),

spare_claim as (

    select
        spare_queue.engine_id as engine_id,
        on_shelf.serial as claimed_serial
    from spare_queue
    left join on_shelf
        on on_shelf.engine_model = spare_queue.engine_model
        and on_shelf.spare_rank = spare_queue.claim_rank

),

parts_roll as (

    select
        engine_model,
        count() as line_count,
        countIf(on_hand < quantity) as short_lines,
        maxIf(lead_hours, on_hand < quantity) as longest_short_lead
    from {{ ref('shop_parts') }}
    group by engine_model

),

free_bays as (

    select
        bay_id,
        planning_slot,
        engine_model,
        row_number() over (partition by planning_slot, engine_model order by bay_id) as bay_rank
    from {{ ref('shop_bays') }}
    where booked_engine_id = ''

),

held_bays as (

    select
        booked_engine_id as engine_id,
        bay_id,
        planning_slot,
        engine_model
    from {{ ref('shop_bays') }}
    where booked_engine_id != ''

),

bay_queue as (

    select
        engine_id,
        planning_slot,
        engine_model,
        row_number() over (
            partition by planning_slot, engine_model
            order by removal_urgency, isNull(predicted_rul_cycles_adjusted), predicted_rul_cycles_adjusted, engine_id
        ) as bay_rank
    from plan
    where removal_action in ('REMOVE_NEXT_SLOT', 'PLAN_REMOVAL')
        and planning_slot in ('THIS_SHIFT', 'NEXT_DAY', 'THIS_WEEK')

),

bay_claim as (

    select
        bay_queue.engine_id as engine_id,
        free_bays.bay_id as bay_id
    from bay_queue
    left join free_bays
        on free_bays.planning_slot = bay_queue.planning_slot
        and free_bays.engine_model = bay_queue.engine_model
        and free_bays.bay_rank = bay_queue.bay_rank

),

joined as (

    select
        plan.engine_id as engine_id,
        plan.engine_model as engine_model,
        plan.removal_action as removal_action,
        plan.removal_reason as removal_reason,
        plan.removal_urgency as removal_urgency,
        plan.predicted_rul_cycles_adjusted as predicted_rul_cycles_adjusted,
        plan.predicted_rul_hours_adjusted as predicted_rul_hours_adjusted,
        plan.planning_slot as planning_slot,
        cast(multiIf(
            plan.removal_action not in ('REMOVE_NEXT_SLOT', 'PLAN_REMOVAL'), 'NOT_REQUIRED',
            spare_claim.claimed_serial is null, 'SHORT',
            'COVERED'
        ) as LowCardinality(String)) as spare_status,
        cast(ifNull(spare_claim.claimed_serial, '') as String) as claimed_serial,
        cast({{ parts_status_sql(
            'plan.planning_slot',
            'parts_roll.line_count',
            'parts_roll.short_lines',
            'parts_roll.longest_short_lead'
        ) }} as LowCardinality(String)) as parts_status,
        cast(multiIf(
            plan.removal_action not in ('REMOVE_NEXT_SLOT', 'PLAN_REMOVAL'), 'NOT_REQUIRED',
            plan.planning_slot = 'UNKNOWN', 'NO_SLOT',
            plan.planning_slot = 'LATER', 'NOT_THIS_WEEK',
            held_bays.bay_id is not null or bay_claim.bay_id is not null, 'BOOKED',
            'NO_BAY'
        ) as LowCardinality(String)) as bay_status,
        cast(ifNull(held_bays.bay_id, ifNull(bay_claim.bay_id, '')) as String) as bay_id,
        cast({{ slots_agree_sql(
            'plan.predicted_rul_hours_adjusted',
            'plan.predicted_rul_cycles_adjusted'
        ) }} as UInt8) as slots_agree
    from plan
    left join spare_claim on spare_claim.engine_id = plan.engine_id
    left join parts_roll on parts_roll.engine_model = plan.engine_model
    left join held_bays
        on held_bays.engine_id = plan.engine_id
        and held_bays.planning_slot = plan.planning_slot
        and held_bays.engine_model = plan.engine_model
    left join bay_claim on bay_claim.engine_id = plan.engine_id

),

decided as (

    select
        *,
        cast({{ shop_release_action(
            'removal_action', 'parts_status', 'spare_status', 'bay_status', 'slots_agree'
        ) }} as LowCardinality(String)) as release_action,
        cast({{ shop_release_reason(
            'removal_action', 'parts_status', 'spare_status', 'bay_status', 'slots_agree'
        ) }} as LowCardinality(String)) as release_reason
    from joined

)

select
    engine_id,
    engine_model,
    removal_action,
    removal_reason,
    removal_urgency,
    predicted_rul_cycles_adjusted,
    predicted_rul_hours_adjusted,
    planning_slot,
    spare_status,
    claimed_serial,
    parts_status,
    bay_status,
    bay_id,
    slots_agree,
    release_action,
    release_reason,
    cast({{ release_urgency('release_action') }} as UInt8) as release_urgency,
    now64(3, 'UTC') as refreshed_at
from decided
