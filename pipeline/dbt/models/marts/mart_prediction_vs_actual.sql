{# Real prices crossed with the LAST prediction made strictly before the sale (a uid can be scored in several batches). #}
with actuals as (
    select uid, priceRange as actual_range, cast(sale_date as date) as sale_date
    from read_csv('{{ var("lake_dir") }}/actuals/*/actuals.csv', header = true, hive_partitioning = true)
    qualify row_number() over (partition by uid order by sale_date desc) = 1
),
ranked as (
    select a.uid, a.actual_range, a.sale_date, p.predicted_range, p.predicted_rank, p.needs_review, p.audit_sample,
           p.scoring_date, p.model_version,
           row_number() over (partition by a.uid order by p.scoring_date desc, p.model_version desc) as rn
    from actuals a
    join {{ ref('mart_predictions') }} p on p.uid = a.uid and p.scoring_date < a.sale_date
)
select r.uid, r.actual_range, ar.range_rank as actual_rank, r.predicted_range, r.predicted_rank, r.needs_review, r.audit_sample,
       r.scoring_date, r.model_version, r.sale_date,
       abs(ar.range_rank - r.predicted_rank) as rank_error, ar.range_rank = r.predicted_rank as is_hit
from ranked r join {{ ref('price_ranges') }} ar on ar.price_range = r.actual_range
where r.rn = 1
