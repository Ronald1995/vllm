# Cross-Architecture Zero-Mismatch DeepSeek-V4.1-Flash Plugin for vLLM

Out-of-tree `vLLM` plugin for NVIDIA H20-3e GPUs enabling exact bitwise log-probability identity (`bit_diffs = 0`, `logp_max_abs_diff = 0.0`, `train_pre_update_ratio_max_abs_err = 0.0`) with Huawei Ascend 950DT (`vllm-ascend`) across rollout, policy verification, and differentiable GRPO training forward passes.

## Files

- `dsv41_xarch_ops.py`: Scheme-1 canonical ops with zero-FMA CUDA Triton Ozaki-I reconstruction and fused `FP4-to-Ozaki` weight slicing kernels.
- `dsv41_xarch_model.py`: 40-layer DeepSeek-V4.1-Flash-1017 canonical backbone keeping FP4/FP8 weights packed and Engram tables `mmap`-backed, with complete Layer-34 shared-state export (`h`, `pre_mix`, `compress_kv`, `topk_idxs_raw`, `index_k`, `candidates`).
- `vllm_xarch_dsv41_plugin.py`: Non-invasive `ModelRegistry` plugin and `Sampler.compute_logprobs` hook.
- `dsv41_h20_vllm_daemon.py`: Persistent H20 rollout daemon supporting live LoRA safetensors hot reload.

## Verified Cross-Vendor Results (4x H20-3e vLLM 0.31.0 <-> 8x Ascend 950DT vLLM-Ascend)

- Gate 1: `20/20` operators SHA-256 bit-identical.
- Gate 2: `40/40` layers + logits/logprobs SHA-256 bit-identical; `0` Prefill vs. Decode mismatches.
- Gate 4 (`B = 32`, `max_new_tokens = 2048`, 2 GSM8K GRPO steps, `8,415` tokens): `0 / 8,415` mismatches across H20 rollout, 950DT verifier, and 950DT canonical-forward GRPO trainer (`ratio_max_abs_err = 0.0`, `ppo_kl = 0.0`) both before and after live LoRA weight sync.
