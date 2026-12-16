# Cross-Vendor Zero-Mismatch Rollout Plugin for vLLM (DeepSeek-V4.1-Flash-1017)

Canonical Scheme-1 cross-architecture rollout plugin (`vllm_xarch_dsv41_plugin.py`, `dsv41_xarch_model.py`, `dsv41_xarch_ops.py`, `dsv41_h20_vllm_daemon.py`) enabling `vLLM 0.31.0` on `4x NVIDIA H20-3e` to produce bitwise-identical (`0` bit diffs) log-probabilities to a standalone pure-PyTorch (`torch 2.10.0 + torch_npu 2.10.0.post7`, zero `vLLM-Ascend` on the training side) full-40-layer GRPO LoRA trainer on `8x Huawei Ascend 950DT`.

## Full-40-Layer LoRA Support (`layers 0..39`, 160 pairs)

- `dsv41_xarch_model.py` mounts canonical Ozaki-I LoRA adapters (`wq_a`, `wkv`, `wo_b`, `gate`, `r=4`, `alpha=16`, `scale=4.0`) across all 40 transformer layers (`LORA_LAYERS = tuple(range(40))`, `4,935,680` params) with hot-reload and deterministic SHA-256 weight fingerprinting.
- `vllm_xarch_dsv41_plugin.py` passes `keep_raw_for_training=False` so H20 rollout keeps minimal HBM footprint while hot-reloading all 40 layers of synced LoRA adapters between RL steps.

## Verified Hardware Results (2-Step GSM8K GRPO, `B=16`, `max_new_tokens=2048`)

- **Step 0** (`1,540` tokens, `len 44..166`): `0 / 1,540` train-vs-rollout bit diffs, `logp_max_abs_diff = 0.0`, `ppo_kl = 0.0`, `40 / 40` LoRA layers updated.
- **Step 1** (`1,926` tokens, `len 60..166`, post live 160-pair 40-layer LoRA sync): `0 / 1,926` train-vs-rollout bit diffs, `logp_max_abs_diff = 0.0`, `ppo_kl = 0.0`, `40 / 40` LoRA layers updated.
- **Total**: **`0 / 3,466` bitwise mismatches**.
