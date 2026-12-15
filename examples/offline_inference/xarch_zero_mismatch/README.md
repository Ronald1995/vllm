# Cross-Architecture Zero-Mismatch (`logp diff = 0`) vLLM Plugin Example (NVIDIA H20 <-> Huawei Ascend 950DT)

Non-invasive out-of-tree `vllm` plugin demonstrating bitwise-identical (`logp diff = 0`, `bit_diffs = 0`)
RL rollout log-probability alignment on full 40-layer **DeepSeek-V4.1-Flash-1017** (Scheme-1 native FP4/FP8+UE8M0
+ zero-copy `mmap` Engram) between **NVIDIA H20 (`vllm`)** and **Huawei Ascend 950DT (`vllm-ascend`)**.

## Components

- `dsv41_xarch_ops.py`: Canonical 0-SFU IEEE-754 primitives + Ozaki-I INT8->INT32 GEMM with zero-FMA PTX
  CUDA Triton slice/reconstruct & fused `FP4-to-Ozaki` kernels (`0.32 ms` dense `[32,5120]x[8192,5120]`,
  `0.70 ms` fused FP4 expert gate+up on H20e) + vectorized 2K `sparse_attn_xarch`.
- `dsv41_xarch_model.py`: 40-layer ragged-batched Scheme-1 DeepSeek-V4.1-Flash backbone with pre-packed
  dense Ozaki-I weights and hot LoRA reload.
- `vllm_xarch_dsv41_plugin.py`: Registers `XArchDeepseekV41ForCausalLM` into `ModelRegistry` and hooks
  `Sampler.compute_logprobs` / V2 `compute_token_logprobs` to `log_softmax_xarch`.
- `dsv41_h20_vllm_daemon.py`: Persistent `vllm.LLM` rollout daemon (`max_model_len=4096, max_num_seqs=32`).

## Verified Results

- `batch_size = 32`, `max_new_tokens = 2048`, 2-step GSM8K GRPO closed loop (`3,325` tokens in Step 0 +
  `5,189` tokens in Step 1 after live LoRA weight sync from Ascend 950DT): **`0 / 8,514` bit diffs**,
  **`logp_max_abs_diff = 0.0`**, **`rollout_probs_diff_max = 0.0`**, **`ppo_kl = 0.0`**.
