-- Physically impossible values (same ranges as config/data.yaml impossible_ranges). Returns the offending rows: any row fails the test.
select uid, ingest_date from {{ ref('stg_properties') }}
where latitude not between -90 and 90 or longitude not between -180 and 180
   or garageSpaces not between 0 and 50 or yearBuilt not between 1600 and 2100
   or numOfPatioAndPorchFeatures not between 0 and 50 or lotSizeSqFt not between 1 and 1000000000
   or avgSchoolRating not between 0 and 10 or MedianStudentsPerTeacher not between 1 and 100
   or numOfBathrooms not between 0 and 50 or numOfBedrooms not between 0 and 50
