# Vanilla MoD resolved for 44 GB GPUs

This package is the user's `InternVL3_vanilla_All_MoD_LoRA` pipeline with the Vanilla-MoD correctness and high-capacity memory fixes applied in place.

## Fixes applied

- strict Vanilla MoD defaults to image-only routing (`conditioning=none`)
- exact global Top-K capacity over the 4096 SAM tokens (padding/window partition does not consume capacity)
- fixed vanilla capacity fallback so unrelated `query_mod_rates` cannot overwrite `vanilla_mod_capacity`
- selected-context QKV projection is fused once when Q/K/V come from the same selected-token tensor
- exact query-chunked global attention to avoid materializing the full high-capacity attention matrix
- memory-efficient gathered SAM decomposed relative-position bias
- attention-chunk checkpointing and routed-block checkpointing during training
- capacity 1.0 remains true dense/full SAM block compute

## High-capacity run

Use `run_internvl3_vanilla_mod_8gpu_highcap.sh` for capacities:

`0.125, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0`

The default query chunk size is 256. If a particular 44 GB node still OOMs, set `SAM_GLOBAL_ATTN_CHUNK_SIZE=128` before launch. This affects memory/runtime only, not routing capacity or attention semantics.
