"""
TAAC 2026 Dataset: loads parquet, converts columnar sequences to event-level
tensors, and produces model-ready batches.
"""
from __future__ import annotations

import pyarrow.parquet as pq
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass

from src.data.schema import (
    ALL_SEQ_SCHEMAS,
    LABEL_POSITIVE_ACTION_TYPE,
    SeqSchema,
    USER_INT_VALUE_FIDS,
    USER_FLOAT_ARRAY_FIDS,
    ITEM_INT_VALUE_FIDS,
    DENSE_DIMS,
)


@dataclass
class TaacSample:
    """A single preprocessed sample ready for tokenization."""

    user_sparse: dict[int, int]  # fid -> int value
    user_dense: dict[int, np.ndarray]  # fid -> float array
    item_sparse: dict[int, int]  # fid -> int value
    # Sequences: list of events, each event is {fid: value}
    action_events: list[dict[int, int]]
    content_events: list[dict[int, int]]
    item_events: list[dict[int, int]]
    label: int  # 0 or 1
    timestamp: int


def _extract_feature_dict(feature_list: np.ndarray) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    """Extract sparse and dense features from a feature list."""
    sparse = {}
    dense = {}
    if feature_list is None or len(feature_list) == 0:
        return sparse, dense

    for feat in feature_list:
        fid = feat["feature_id"]
        vtype = feat["feature_value_type"]

        if vtype == "int_value":
            val = feat["int_value"]
            if val is not None:
                sparse[fid] = int(val)
        elif vtype == "float_array":
            arr = feat["float_array"]
            if arr is not None:
                dense[fid] = np.array(arr, dtype=np.float32)
        # int_array and int_array_and_float_array handled as sparse for now
        # (will be expanded in tokenizer)

    return sparse, dense


def _columnar_to_events(
    seq_array: np.ndarray,
    schema: SeqSchema,
    max_len: int,
) -> list[dict[int, int]]:
    """
    Convert columnar sequence storage to event-level dicts.

    The parquet stores sequences as parallel arrays:
      [{fid: 19, int_array: [v1, v2, ...]}, {fid: 20, int_array: [v1, v2, ...]}, ...]

    We convert to:
      [{19: v1, 20: v1, ...}, {19: v2, 20: v2, ...}, ...]

    Takes the most recent max_len events (arrays are sorted by timestamp descending).
    """
    if seq_array is None or len(seq_array) == 0:
        return []

    # Build {fid: array} mapping
    fid_to_array: dict[int, np.ndarray] = {}
    for entry in seq_array:
        fid = entry["feature_id"]
        arr = entry["int_array"]
        if arr is not None and len(arr) > 0:
            fid_to_array[fid] = arr

    if not fid_to_array:
        return []

    # All arrays should have the same length (columnar invariant)
    seq_len = len(next(iter(fid_to_array.values())))

    # Take most recent max_len events (index 0 is most recent)
    actual_len = min(seq_len, max_len)

    events = []
    for i in range(actual_len):
        event = {}
        for fid in schema.feature_ids:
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
        user_sparse, user_dense = _extract_feature_dict(row["user_feature"])
        item_sparse, _ = _extract_feature_dict(row["item_feature"])

        # Sequential features (columnar -> events)
        sf = row["seq_feature"]
        from src.data.schema import ACTION_SEQ, CONTENT_SEQ, ITEM_SEQ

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
            user_sparse=user_sparse,
            user_dense=user_dense,
            item_sparse=item_sparse,
            action_events=action_events,
            content_events=content_events,
            item_events=item_events,
            label=label,
            timestamp=int(row["timestamp"]),
        )


def collate_fn(samples: list[TaacSample]) -> dict[str, torch.Tensor]:
    """
    Collate samples into padded tensors for batch training.

    Returns dict with:
      - user_sparse: (B, num_user_sparse_fids)  LongTensor
      - user_dense_68: (B, 256) FloatTensor
      - user_dense_81: (B, 320) FloatTensor
      - item_sparse: (B, num_item_sparse_fids)  LongTensor
      - action_ids: (B, max_action_len)  LongTensor  (primary ID feature)
      - action_mask: (B, max_action_len) BoolTensor
      - content_ids: (B, max_content_len) LongTensor
      - content_mask: (B, max_content_len) BoolTensor
      - item_ids: (B, max_item_len) LongTensor
      - item_mask: (B, max_item_len) BoolTensor
      - labels: (B,) FloatTensor
    """
    batch_size = len(samples)

    # --- User sparse ---
    user_sparse_list = []
    for s in samples:
        row = [s.user_sparse.get(fid, 0) for fid in USER_INT_VALUE_FIDS]
        user_sparse_list.append(row)
    user_sparse = torch.tensor(user_sparse_list, dtype=torch.long)

    # --- User dense ---
    user_dense_68 = torch.zeros(batch_size, DENSE_DIMS[68])
    user_dense_81 = torch.zeros(batch_size, DENSE_DIMS[81])
    for i, s in enumerate(samples):
        if 68 in s.user_dense:
            user_dense_68[i] = torch.from_numpy(s.user_dense[68][: DENSE_DIMS[68]])
        if 81 in s.user_dense:
            user_dense_81[i] = torch.from_numpy(s.user_dense[81][: DENSE_DIMS[81]])

    # --- Item sparse ---
    item_sparse_list = []
    for s in samples:
        row = [s.item_sparse.get(fid, 0) for fid in ITEM_INT_VALUE_FIDS]
        item_sparse_list.append(row)
    item_sparse = torch.tensor(item_sparse_list, dtype=torch.long)

    # --- Sequences (pad to max length in batch, using primary ID) ---
    from src.data.schema import ACTION_SEQ, CONTENT_SEQ, ITEM_SEQ

    def _pad_seq_ids(events_list: list[list[dict[int, int]]], id_fid: int):
        max_len = max(len(events) for events in events_list) if events_list else 0
        max_len = max(max_len, 1)  # at least 1 to avoid empty tensor
        ids = torch.zeros(batch_size, max_len, dtype=torch.long)
        mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for i, events in enumerate(events_list):
            for j, event in enumerate(events):
                ids[i, j] = event.get(id_fid, 0)
                mask[i, j] = True
        return ids, mask

    action_ids, action_mask = _pad_seq_ids(
        [s.action_events for s in samples], ACTION_SEQ.id_fid
    )
    content_ids, content_mask = _pad_seq_ids(
        [s.content_events for s in samples], CONTENT_SEQ.id_fid
    )
    item_ids, item_mask = _pad_seq_ids(
        [s.item_events for s in samples], ITEM_SEQ.id_fid
    )

    labels = torch.tensor([s.label for s in samples], dtype=torch.float)

    return {
        "user_sparse": user_sparse,
        "user_dense_68": user_dense_68,
        "user_dense_81": user_dense_81,
        "item_sparse": item_sparse,
        "action_ids": action_ids,
        "action_mask": action_mask,
        "content_ids": content_ids,
        "content_mask": content_mask,
        "item_ids": item_ids,
        "item_mask": item_mask,
        "labels": labels,
    }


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
