{# Performance per scoring batch once prices arrive: counts and accuracy. Business cost and QWK are computed by `pricerange monitor`. #}
select
    scoring_date, model_version,
    count(*) as n_matched,
    avg(case when is_hit then 1.0 else 0.0 end) as accuracy,
    avg(case when rank_error <= 1 then 1.0 else 0.0 end) as within_one,
    avg(rank_error) as mean_rank_error,
    avg(case when needs_review then 1.0 else 0.0 end) as share_reviewed,
    avg(case when not needs_review and is_hit then 1.0 when not needs_review then 0.0 end) as accuracy_not_reviewed,
    sum(case when audit_sample then 1 else 0 end) as audit_n
from {{ ref('mart_prediction_vs_actual') }}
group by 1, 2
