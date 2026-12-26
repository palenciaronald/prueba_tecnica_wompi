"""Population segmentation (descriptive) and one-model-or-several diagnosis (development data only)."""

from pricerange.segmentation.clustering import (
    SegmentationModel,
    align_labels,
    eta_squared,
    grid_majority,
    kmeans_sweep,
    null_silhouette,
    order_labels,
    pca_projection,
    profile_segments,
    segment_matrix,
    variable_contribution,
)
from pricerange.segmentation.diagnosis import (
    decide_segmentation,
    error_segments,
    paired_diff,
    segment_report,
)
from pricerange.segmentation.models import (
    SegmentedModel,
    cv_alternatives,
    fold_fit_diagnostics,
    learning_curve,
)

__all__ = [
    "SegmentationModel",
    "SegmentedModel",
    "align_labels",
    "cv_alternatives",
    "decide_segmentation",
    "eta_squared",
    "error_segments",
    "fold_fit_diagnostics",
    "grid_majority",
    "kmeans_sweep",
    "learning_curve",
    "null_silhouette",
    "order_labels",
    "paired_diff",
    "pca_projection",
    "profile_segments",
    "segment_matrix",
    "segment_report",
    "variable_contribution",
]
