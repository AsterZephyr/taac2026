"""
Feature schema definition for TAAC 2026 dataset.

Based on EDA findings from the demo dataset (1000 samples).
All feature_ids are anonymized integers.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SeqSchema:
    """Schema for one sequence type."""

    name: str
    feature_ids: tuple[int, ...]
    timestamp_fid: int  # which feature_id is the timestamp
    id_fid: int  # which feature_id is the primary item/content ID
    avg_length: int  # average sequence length from EDA


# ---------- Non-sequential feature IDs ----------

# User features by value_type
USER_INT_VALUE_FIDS: tuple[int, ...] = (
    1, 3, 4, 50, 51, 52, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    65, 66, 76, 80, 82, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
    96, 97, 98, 99, 100, 101, 102, 103, 104, 105,
)
USER_INT_ARRAY_FIDS: tuple[int, ...] = (5, 18, 53, 54, 67, 74)
USER_FLOAT_ARRAY_FIDS: tuple[int, ...] = (68, 81)  # dim=256, dim=320

# Combo features: int_array + float_array paired
# Group A (69-73): variable-length, int_array=category IDs, float_array=weights/counts
#   -> weighted sum of ID embeddings
USER_COMBO_WEIGHTED_FIDS: tuple[int, ...] = (69, 70, 71, 72, 73)
# Group B (83-85): fixed 10-dim, int_array=position [1..10], float_array=embedding values
#   -> use float_array directly as 10-dim dense vector
USER_COMBO_DENSE_FIDS: tuple[int, ...] = (83, 84, 85)
USER_COMBO_DENSE_DIM: int = 10  # fixed dimension for fids 83-85

# Item features
ITEM_INT_VALUE_FIDS: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 75, 77, 78, 79,
)
ITEM_INT_ARRAY_FIDS: tuple[int, ...] = (14,)

# ---------- Sequential feature schemas ----------

ACTION_SEQ = SeqSchema(
    name="action_seq",
    feature_ids=(19, 20, 21, 22, 23, 24, 25, 26, 27, 28),
    timestamp_fid=28,
    id_fid=25,  # max cardinality 279K, likely item_id
    avg_length=2551,
)

CONTENT_SEQ = SeqSchema(
    name="content_seq",
    feature_ids=(40, 41, 42, 43, 44, 45, 46, 47, 48),
    timestamp_fid=41,
    id_fid=40,  # max cardinality 62K, likely content_id
    avg_length=750,
)

ITEM_SEQ = SeqSchema(
    name="item_seq",
    feature_ids=(29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 49),
    timestamp_fid=29,
    id_fid=31,  # max cardinality 579K, likely item_id
    avg_length=497,
)

ALL_SEQ_SCHEMAS = (ACTION_SEQ, CONTENT_SEQ, ITEM_SEQ)

# Non-timestamp feature IDs per sequence (used for multi-feature event encoding)
ACTION_SEQ_SPARSE_FIDS: tuple[int, ...] = tuple(
    fid for fid in ACTION_SEQ.feature_ids if fid != ACTION_SEQ.timestamp_fid
)
CONTENT_SEQ_SPARSE_FIDS: tuple[int, ...] = tuple(
    fid for fid in CONTENT_SEQ.feature_ids if fid != CONTENT_SEQ.timestamp_fid
)
ITEM_SEQ_SPARSE_FIDS: tuple[int, ...] = tuple(
    fid for fid in ITEM_SEQ.feature_ids if fid != ITEM_SEQ.timestamp_fid
)

# ---------- Label ----------

LABEL_POSITIVE_ACTION_TYPE = 2  # CVR target (from EDA: action_type=2 is conversion)

# ---------- Embedding table sizes (from EDA, 1000 sample estimates) ----------
# These will need to be updated with the full dataset.

# Sparse feature cardinalities (upper bound from demo + margin)
SPARSE_CARDINALITIES: dict[int, int] = {
    # User int_value features
    1: 8, 3: 512, 4: 512, 50: 128, 51: 4, 52: 16,
    55: 8, 56: 16, 57: 64, 58: 512, 59: 1024, 60: 32,
    61: 1024, 62: 256, 63: 4, 64: 32, 65: 32, 66: 8,
    76: 64, 80: 128, 82: 16, 86: 4, 87: 64, 88: 16,
    89: 8, 90: 8, 91: 16, 92: 8, 93: 8, 94: 4,
    95: 4, 96: 4, 97: 4, 98: 8, 99: 8, 100: 8,
    101: 8, 102: 4, 103: 16, 104: 16, 105: 16,
    # Item int_value features
    6: 256, 7: 512, 8: 1024, 9: 512, 10: 1024,
    11: 64, 12: 256, 13: 256, 15: 1024, 16: 16,
    75: 8, 77: 64, 78: 128, 79: 256,
    # Sequence sparse features (action_type etc.)
    19: 8, 20: 1024, 21: 4096, 22: 8192, 23: 8192,
    24: 131072, 25: 524288, 26: 128, 27: 32, 30: 128,
    31: 1048576, 32: 1024, 33: 8192, 34: 16, 35: 8,
    36: 65536, 37: 4096, 38: 262144, 39: 8192, 49: 2097152,
    40: 131072, 42: 32, 43: 16, 44: 1024, 45: 4096,
    46: 8192, 47: 8192, 48: 32,
    # Combo weighted feature IDs (category IDs within the int_array)
    69: 16, 70: 64, 71: 64, 72: 512, 73: 1024,
    # Int array features (multi-value sparse)
    5: 8, 18: 1024, 53: 8, 54: 16, 67: 4, 74: 16,
    # Item int_array
    14: 4096,
}

# Dense feature dimensions
DENSE_DIMS: dict[int, int] = {
    68: 256,
    81: 320,
}

# Combo weighted features: max number of IDs per feature
COMBO_WEIGHTED_MAX_LEN: dict[int, int] = {
    69: 8, 70: 16, 71: 16, 72: 64, 73: 64,
}

# Int array features: max array length
INT_ARRAY_MAX_LEN: dict[int, int] = {
    5: 4, 18: 16, 53: 4, 54: 8, 67: 4, 74: 4,
    14: 16,  # item int_array
}
