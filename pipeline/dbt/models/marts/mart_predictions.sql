{# Every prediction of every batch, by uid, scoring_date and model_version; is_latest marks the newest one of each uid. #}
select
    p.uid, p.priceRange as predicted_range, r.range_rank as predicted_rank,
    p.p_0, p.p_1, p.p_2, p.p_3, p.p_4, p.confidence, p.expected_cost, p.needs_review, p.audit_sample,
    cast(p.scoring_date as date) as scoring_date, p.model_version,
    row_number() over (partition by p.uid order by p.scoring_date desc, p.model_version desc) = 1 as is_latest
from read_parquet('{{ var("lake_dir") }}/predictions/*/*/predictions.parquet', hive_partitioning = true) p
join {{ ref('price_ranges') }} r on r.price_range = p.priceRange
