select uid, scoring_date from {{ ref('mart_predictions') }} where abs(p_0 + p_1 + p_2 + p_3 + p_4 - 1) > 0.001
