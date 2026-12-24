# Modelo de datos
- **Entrada**: uid (único, no nulo), city, description (puede ser nula), homeType, latitude,
  longitude, garageSpaces, hasSpa, yearBuilt, numOfPatioAndPorchFeatures, lotSizeSqFt,
  avgSchoolRating, MedianStudentsPerTeacher, numOfBathrooms, numOfBedrooms.
- **Objetivo**: priceRange ∈ {0-250000 < 250000-350000 < 350000-450000 < 450000-650000 < 650000+}.
- **Predicción**: ver `contracts/cli.md`.
- **Resultado real**: uid, priceRange, sale_date.
- **Metadata**: version, created_at, seed, git_commit, features, params, cv_metrics, test_metrics,
  class_order, reference_distributions (para PSI/CSI).
