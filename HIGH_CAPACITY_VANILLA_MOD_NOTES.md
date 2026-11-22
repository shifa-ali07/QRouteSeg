# High-capacity Vanilla MoD memory patch

This patch keeps the corrected global top-k vanilla-MoD behavior and adds an exact, memory-efficient attention path so the training schedule can include 70%, 80%, 90%, and 100% capacities on 44 GB GPUs.

## What changed

1. **Chunked global attention (exact math)**
   - Global attention queries are processed in chunks (default 256; configurable with `SAM_GLOBAL_ATTN_CHUNK_SIZE`).
   - Softmax is still taken over the complete selected K/V set for each query, so query chunking does not alter the attention definition.
   - Q/K/V are still projected once. In selected-context mode, fused QKV is called once on the selected-token tensor.

2. **Memory-efficient gathered SAM relative-position bias**
   - The old selected-K/V path materialized `[Q, K, head_dim]` relative-position tensors.
   - The new implementation contracts the query with the H/W relative-position tables first, then gathers key coordinates.
   - This is mathematically equivalent but substantially reduces temporary memory at 70-100% capacity.

3. **Attention-chunk activation checkpointing**
   - During training, each global-attention query chunk is checkpointed and recomputed during backward instead of storing a large attention probability tensor for every chunk.
   - Controlled by `SAM_GLOBAL_ATTN_CHUNK_CHECKPOINT=1`.

4. **SAM routed-block checkpointing**
   - Vanilla-MoD routed blocks are checkpointed during training, including the full-compute 100% capacity case.
   - Controlled by `SAM_MOD_BLOCK_CHECKPOINT=1`.
   - This reduces activation memory across layers without changing forward values or gradients.

5. **100% capacity remains true dense SAM compute**
   - Capacity `1.0` still bypasses the router and runs the full SAM block on all 4096 tokens.
   - Large/global dense attention uses the same exact chunked implementation to avoid allocating one 4096x4096 attention matrix per head at once.

## Recommended environment

```bash
export SAM_MEMORY_EFFICIENT_GLOBAL_ATTN=1
export SAM_GLOBAL_ATTN_CHUNK_SIZE=256
export SAM_GLOBAL_ATTN_CHUNK_CHECKPOINT=1
export SAM_MOD_BLOCK_CHECKPOINT=1
export SAM_DENSE_GLOBAL_ATTN_CHUNK_THRESHOLD=1024
```

If 256-query chunks are still too large on a particular node, use `SAM_GLOBAL_ATTN_CHUNK_SIZE=128`. This changes only memory/performance, not the attention result.

## Verification performed

- Python syntax compilation passed.
- Chunked selected/global attention matched the original dense attention numerically (max forward error about 6e-8 in FP32 toy test).
- Input and QKV gradients matched the original attention in the toy test.
- Chunk checkpoint backward produced finite gradients for input, QKV, and projection weights.
- Routed-block checkpointing matched non-checkpointed forward outputs and QKV gradients exactly in toy tests.
- Fresh forward/backward tests passed at capacities 0.7, 0.8, 0.9, and 1.0.
