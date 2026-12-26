select uid from {{ ref('mart_prediction_vs_actual') }} where scoring_date >= sale_date
