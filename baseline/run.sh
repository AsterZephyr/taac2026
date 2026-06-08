#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: Tier 1 hyperparams + DCN-V2 CrossNet ----
# Changes from baseline (AUC 0.8610):
#   d_model 64->128, num_hyformer_blocks 2->4, use_rope on,
#   emb_skip_threshold 100K->1M, num_cross_layers 3, dropout 0.01->0.03
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --d_model 128 \
    --emb_dim 64 \
    --num_hyformer_blocks 4 \
    --num_heads 4 \
    --use_rope \
    --num_cross_layers 3 \
    --dropout_rate 0.03 \
    --seq_max_lens "seq_a:200,seq_b:200,seq_c:256,seq_d:256" \
    --num_workers 4 \
    "$@"
