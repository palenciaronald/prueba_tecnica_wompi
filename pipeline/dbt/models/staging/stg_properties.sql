{{ config(materialized='external', location=var('lake_dir') ~ '/staging/stg_properties.parquet') }}
{# Rows of every raw batch that arrived, typed. NOT features: only cleaning of types and bookkeeping columns. #}
select
    cast(uid as bigint)                       as uid,
    cast(city as varchar)                     as city,
    coalesce(cast(description as varchar), '') as description,
    cast(homeType as varchar)                 as homeType,
    cast(latitude as double)                  as latitude,
    cast(longitude as double)                 as longitude,
    cast(garageSpaces as double)              as garageSpaces,
    cast(hasSpa as boolean)                   as hasSpa,
    cast(yearBuilt as double)                 as yearBuilt,
    cast(numOfPatioAndPorchFeatures as double) as numOfPatioAndPorchFeatures,
    cast(lotSizeSqFt as double)               as lotSizeSqFt,
    cast(avgSchoolRating as double)           as avgSchoolRating,
    cast(MedianStudentsPerTeacher as double)  as MedianStudentsPerTeacher,
    cast(numOfBathrooms as double)            as numOfBathrooms,
    cast(numOfBedrooms as double)             as numOfBedrooms,
    cast(ingest_date as date)                 as ingest_date,
    regexp_extract(filename, '[^/]+$')        as source_file,
    contains(filename, 'SIMULATED')           as is_simulated
from read_csv('{{ var("lake_dir") }}/raw/*/*.csv', hive_partitioning = true, filename = true, header = true, union_by_name = true,
              types = {'hasSpa': 'VARCHAR'})
