"""
TAAC 2026 Dataset: loads parquet, converts columnar sequences to event-level
tensors, and produces model-ready batches.

V2: Full multi-feature sequence tokens + combo/int_array user features.
"""
from __future__ import annotations

import pyarrow.parquet as pq
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass, field

from src.data.schema import (
    ACTION_SEQ, CONTENT_SEQ, ITEM_SEQ,
    ACTION_SEQ_SPARSE_FIDS, CONTENT_SEQ_SPARSE_FIDS, ITEM_SEQ_SPARSE_FIDS,
    ALL_SEQ_SCHEMAS,
    LABEL_POSITIVE_ACTION_TYPE,
    SeqSchema,
    USER_INT_VALUE_FIDS,
    USER_INT_ARRAY_FIDS,
    USER_FLOAT_ARRAY_FIDS,
    USER_COMBO_WEIGHTED_FIDS,
    USER_COMBO_DENSE_FIDS,
    USER_COMBO_DENSE_DIM,
    ITEM_INT_VALUE_FIDS,
    ITEM_INT_ARRAY_FIDS,
    DENSE_DIMS,
    COMBO_WEIGHTED_MAX_LEN,
    INT_ARRAY_MAX_LEN,
)


@dataclass
class TaacSample:
    """A single preprocessed sample ready for tokenization."""

    # Non-sequential features
    user_sparse: dict[int, int]  # fid -> int value
    user_dense: dict[int, np.ndarray]  # fid -> float array (fid 68, 81)
    user_combo_weighted: dict[int, tuple[np.ndarray, np.ndarray]]  # fid -> (ids, weights)
    user_combo_dense: dict[int, np.ndarray]  # fid -> float array (fid 83, 84, 85)
    user_int_array: dict[int, np.ndarray]  # fid -> int array (multi-value sparse)
    item_sparse: dict[int, int]  # fid -> int value
    item_int_array: dict[int, np.ndarray]  # fid -> int array

    # Sequences: list of events, each event is {fid: value} (all sparse fids, no timestamp)
    action_events: list[dict[int, int]]
    content_events: list[dict[int, int]]
    item_events: list[dict[int, int]]

    label: int  # 0 or 1
    timestamp: int


def _extract_features(
    feature_list: np.ndarray,
) -> tuple[dict[int, int], dict[int, np.ndarray], dict[int, tuple], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """
    Extract all feature types from a feature list.

    Returns:
        (sparse, dense, combo_weighted, combo_dense, int_arrays)
    """
    sparse: dict[int, int] = {}
    dense: dict[int, np.ndarray] = {}
    combo_weighted: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    combo_dense: dict[int, np.ndarray] = {}
    int_arrays: dict[int, np.ndarray] = {}

    if feature_list is None or len(feature_list) == 0:
        return sparse, dense, combo_weighted, combo_dense, int_arrays

    combo_w_set = set(USER_COMBO_WEIGHTED_FIDS)
    combo_d_set = set(USER_COMBO_DENSE_FIDS)

    for feat in feature_list:
        fid = int(feat["feature_id"])
        vtype = feat["feature_value_type"]

        if vtype == "int_value":
            val = feat["int_value"]
            if val is not None:
                sparse[fid] = int(val)

        elif vtype == "float_array":
            arr = feat["float_array"]
            if arr is not None:
                dense[fid] = np.array(arr, dtype=np.float32)

        elif vtype == "int_array_and_float_array":
            ia = feat["int_array"]
            fa = feat["float_array"]
            if fid in combo_d_set:
                # Group B (83-85): fixed dim embedding, just use float_array
                if fa is not None:
                    combo_dense[fid] = np.array(fa, dtype=np.float32)
            elif fid in combo_w_set:
                # Group A (69-73): weighted multi-value
                if ia is not None and fa is not None:
                    combo_weighted[fid] = (
                        np.array(ia, dtype=np.int64),
                        np.array(fa, dtype=np.float32),
                    )

        elif vtype == "int_array":
            arr = feat["int_array"]
            if arr is not None:
                int_arrays[fid] = np.array(arr, dtype=np.int64)

    return sparse, dense, combo_weighted, combo_dense, int_arrays


def _columnar_to_events(
    seq_array: np.ndarray,
    schema: SeqSchema,
    max_len: int,
) -> list[dict[int, int]]:
    """
    Convert columnar sequence storage to event-level dicts.

    Takes the most recent max_len events (index 0 = most recent).
    Excludes the timestamp feature (used for ordering only).
    """
    if seq_array is None or len(seq_array) == 0:
        return []

    fid_to_array: dict[int, np.ndarray] = {}
    for entry in seq_array:
        fid = int(entry["feature_id"])
        arr = entry["int_array"]
        if arr is not None and len(arr) > 0:
            fid_to_array[fid] = arr

    if not fid_to_array:
        return []

    seq_len = len(next(iter(fid_to_array.values())))
    actual_len = min(seq_len, max_len)

    # Exclude timestamp from event features
    sparse_fids = [fid for fid in schema.feature_ids if fid != schema.timestamp_fid]

    events = []
    for i in range(actual_len):
        event = {}
        for fid in sparse_fids:
            arr = fid_to_array.get(fid)
            if arr is not None and i < len(arr):
                event[fid] = int(arr[i])
        events.append(event)

    return events


class TaacDataset(Dataset):
    """PyTorch Dataset for TAAC 2026."""

    def __init__(
        self,
        parquet_path: str,
        max_action_len: int = 512,
        max_content_len: int = 256,
        max_item_len: int = 256,
    ):
        table = pq.read_table(parquet_path)
        self.df = table.to_pandas()
        self.max_lens = {
            "action_seq": max_action_len,
            "content_seq": max_content_len,
            "item_seq": max_item_len,
        }

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> TaacSample:
        row = self.df.iloc[idx]

        # Non-sequential features
        u_sparse, u_dense, u_combo_w, u_combo_d, u_int_arr = _extract_features(
            row["user_feature"]
        )
        i_sparse, _, _, _, i_int_arr = _extract_features(row["item_feature"])

        # Sequential features (columnar -> events)
        sf = row["seq_feature"]
        action_events = _columnar_to_events(
            sf["action_seq"], ACTION_SEQ, self.max_lens["action_seq"]
        )
        content_events = _columnar_to_events(
            sf["content_seq"], CONTENT_SEQ, self.max_lens["content_seq"]
        )
        item_events = _columnar_to_events(
            sf["item_seq"], ITEM_SEQ, self.max_lens["item_seq"]
        )

        # Label
        label_list = row["label"]
        label = 0
        if label_list is not None and len(label_list) > 0:
            label = 1 if label_list[0]["action_type"] == LABEL_POSITIVE_ACTION_TYPE else 0

        return TaacSample(
            user_sparse=u_sparse,
            user_dense=u_dense,
            user_combo_weighted=u_combo_w,
            user_combo_dense=u_combo_d,
            user_int_array=u_int_arr,
            item_sparse=i_sparse,
            item_int_array=i_int_arr,
            action_events=action_events,
            content_events=content_events,
            item_events=item_events,
            label=label,
            timestamp=int(row["timestamp"]),
        )


def _pad_seq_multi_feature(
    events_list: list[list[dict[int, int]]],
    feature_ids: tuple[int, ...],
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pad sequences with multiple features per event.

    Returns:
        features: (B, max_len, num_features) LongTensor
        mask: (B, max_len) BoolTensor
    """
    max_len = max((len(events) for events in events_list), default=0)
    max_len = max(max_len, 1)
    num_feats = len(feature_ids)

    features = torch.zeros(batch_size, max_len, num_feats, dtype=torch.long)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for i, events in enumerate(events_list):
        for j, event in enumerate(events):
            for k, fid in enumerate(feature_ids):
                features[i, j, k] = event.get(fid, 0)
            mask[i, j] = True

    return features, mask


def _pad_combo_weighted(
    samples: list[TaacSample],
    fid: int,
    max_len: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pad combo weighted features.

    Returns:
        ids: (B, max_len) LongTensor
        weights: (B, max_len) FloatTensor
        mask: (B, max_len) BoolTensor
    """
    ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    weights = torch.zeros(batch_size, max_len, dtype=torch.float)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for i, s in enumerate(samples):
        combo = s.user_combo_weighted.get(fid)
        if combo is not None:
            id_arr, wt_arr = combo
            n = min(len(id_arr), max_len)
            ids[i, :n] = torch.from_numpy(id_arr[:n])
            weights[i, :n] = torch.from_numpy(wt_arr[:n])
            mask[i, :n] = True

    return ids, weights, mask


def _pad_int_array(
    samples: list[TaacSample],
    fid: int,
    max_len: int,
    batch_size: int,
    source: str = "user",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pad int_array features.

    Returns:
        ids: (B, max_len) LongTensor
        mask: (B, max_len) BoolTensor
    """
    ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    mask_t = torch.zeros(batch_size, max_len, dtype=torch.bool)

    for i, s in enumerate(samples):
        arr_dict = s.user_int_array if source == "user" else s.item_int_array
        arr = arr_dict.get(fid)
        if arr is not None:
            n = min(len(arr), max_len)
            ids[i, :n] = torch.from_numpy(arr[:n])
            mask_t[i, :n] = True

    return ids, mask_t


def collate_fn(samples: list[TaacSample]) -> dict[str, torch.Tensor]:
    """
    Collate samples into padded tensors for batch training.

    Returns dict with:
      Non-sequential:
        - user_sparse: (B, 41)
        - user_dense_68: (B, 256)
        - user_dense_81: (B, 320)
        - user_combo_dense_{83,84,85}: (B, 10)
        - user_combo_w_{fid}_ids: (B, max_len), _weights: (B, max_len), _mask: (B, max_len)
        - user_int_arr_{fid}_ids: (B, max_len), _mask: (B, max_len)
        - item_sparse: (B, 14)
        - item_int_arr_14_ids: (B, max_len), _mask: (B, max_len)
      Sequential (multi-feature):
        - action_feats: (B, L, 9)   action_mask: (B, L)
        - content_feats: (B, L, 8)  content_mask: (B, L)
        - item_feats: (B, L, 11)    item_mask: (B, L)
      Label:
        - labels: (B,)
    """
    batch_size = len(samples)
    result: dict[str, torch.Tensor] = {}

    # --- User sparse ---
    user_sparse_list = []
    for s in samples:
        row = [s.user_sparse.get(fid, 0) for fid in USER_INT_VALUE_FIDS]
        user_sparse_list.append(row)
    result["user_sparse"] = torch.tensor(user_sparse_list, dtype=torch.long)

    # --- User dense (float_array) ---
    for dense_fid in USER_FLOAT_ARRAY_FIDS:
        dim = DENSE_DIMS[dense_fid]
        t = torch.zeros(batch_size, dim)
        for i, s in enumerate(samples):
            arr = s.user_dense.get(dense_fid)
            if arr is not None:
                t[i] = torch.from_numpy(arr[:dim])
        result[f"user_dense_{dense_fid}"] = t

    # --- User combo dense (fid 83, 84, 85) ---
    for fid in USER_COMBO_DENSE_FIDS:
        t = torch.zeros(batch_size, USER_COMBO_DENSE_DIM)
        for i, s in enumerate(samples):
            arr = s.user_combo_dense.get(fid)
            if arr is not None:
                n = min(len(arr), USER_COMBO_DENSE_DIM)
                t[i, :n] = torch.from_numpy(arr[:n])
        result[f"user_combo_dense_{fid}"] = t

    # --- User combo weighted (fid 69-73) ---
    for fid in USER_COMBO_WEIGHTED_FIDS:
        max_len = COMBO_WEIGHTED_MAX_LEN[fid]
        ids, weights, mask = _pad_combo_weighted(samples, fid, max_len, batch_size)
        result[f"user_combo_w_{fid}_ids"] = ids
        result[f"user_combo_w_{fid}_weights"] = weights
        result[f"user_combo_w_{fid}_mask"] = mask

    # --- User int_array (multi-value sparse) ---
    for fid in USER_INT_ARRAY_FIDS:
        max_len = INT_ARRAY_MAX_LEN[fid]
        ids, mask = _pad_int_array(samples, fid, max_len, batch_size, source="user")
        result[f"user_int_arr_{fid}_ids"] = ids
        result[f"user_int_arr_{fid}_mask"] = mask

    # --- Item sparse ---
    item_sparse_list = []
    for s in samples:
        row = [s.item_sparse.get(fid, 0) for fid in ITEM_INT_VALUE_FIDS]
        item_sparse_list.append(row)
    result["item_sparse"] = torch.tensor(item_sparse_list, dtype=torch.long)

    # --- Item int_array ---
    for fid in ITEM_INT_ARRAY_FIDS:
        max_len = INT_ARRAY_MAX_LEN[fid]
        ids, mask = _pad_int_array(samples, fid, max_len, batch_size, source="item")
        result[f"item_int_arr_{fid}_ids"] = ids
        result[f"item_int_arr_{fid}_mask"] = mask

    # --- Sequences (multi-feature per event) ---
    action_feats, action_mask = _pad_seq_multi_feature(
        [s.action_events for s in samples], ACTION_SEQ_SPARSE_FIDS, batch_size
    )
    result["action_feats"] = action_feats
    result["action_mask"] = action_mask

    content_feats, content_mask = _pad_seq_multi_feature(
        [s.content_events for s in samples], CONTENT_SEQ_SPARSE_FIDS, batch_size
    )
    result["content_feats"] = content_feats
    result["content_mask"] = content_mask

    item_feats, item_mask = _pad_seq_multi_feature(
        [s.item_events for s in samples], ITEM_SEQ_SPARSE_FIDS, batch_size
    )
    result["item_feats"] = item_feats
    result["item_mask"] = item_mask

    # --- Labels ---
    result["labels"] = torch.tensor([s.label for s in samples], dtype=torch.float)

    return result


def create_dataloader(
    parquet_path: str,
    batch_size: int = 32,
    max_action_len: int = 512,
    max_content_len: int = 256,
    max_item_len: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader for the TAAC dataset."""
    dataset = TaacDataset(
        parquet_path,
        max_action_len=max_action_len,
        max_content_len=max_content_len,
        max_item_len=max_item_len,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
