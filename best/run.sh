#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Exp AA: Exp V + mildly lower dense LR ----
# Base: Exp V (label_smoothing=0.01, AUC 0.850312)
# Changes:
#   dense AdamW lr 1e-4 -> 7.5e-5
# Rationale:
#   Exp V is the current best and Exp W showed lr=7.5e-5 is a small positive
#   single-factor change over Exp O. This tests whether the two low-risk
#   optimizer/label-space regularizers stack without changing model structure.
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --hash_bucket_size 0 \
    --d_model 128 \
    --emb_dim 64 \
    --num_hyformer_blocks 2 \
    --num_heads 4 \
    --seq_encoder_type longer \
    --seq_top_k 100 \
    --num_cross_layers 0 \
    --dropout_rate 0.03 \
    --batch_size 128 \
    --lr 7.5e-5 \
    --use_time_features \
    --dense_separate_fid 61 \
    --dense_drop_rest \
    --use_cosine_schedule \
    --null_feature_ids "u49,u62,u63,u64,u66,i83,i84,i85" \
    --seq_max_lens "seq_a:200,seq_b:200,seq_c:256,seq_d:256" \
    --label_smoothing 0.01 \
    --num_workers 4 \
    "$@"
