# Mistral 5 Nano (`nemochonk`) SoloSpec Training & Adaptation Tools

Clean-room Apache-2.0 offline training pipeline for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`) SoloSpec LoRA adapters (`adapter_model.safetensors`, `adapter_config.json`, `solospec_config.json`) and LiteTree 2-gram heads (`litetree.safetensors`, `litetree.json`), aligned with `keel/include/kps/keel/vellum_solospec.hpp`.

## Architecture Support

`train_nano_solospec.py` reads the production GGUF via zero-copy read-only `mmap`, derives per-block roles dynamically from GGUF tensors, and dequantizes `Q8_0` and `OCP MXFP4` weights on the fly (vectorized PyTorch or Apple Metal compute shaders on MPS):

- **3-stream Wide Residual hyper-connections**: `hc_{attn,ffn}_{read,write,mix}`, `hc_moe_read`, `hc_head_read`
- **Gated Delta Product (GDP) blocks**: `24` heads (`dk=128`, `dv=64`), `3`-Householder delta updates, causal `conv1d(k=4)` + SiLU, Mamba2 gated RMSNorm; read-only transient conv/SSM scratch during SoloSpec draft passes
- **DSA Sparse MQA-256 blocks**: `16` Q heads, `1` KV head, `head_dim = 256` (NoPE), top-2048 4-head lightning indexer (`dsa_head_dim = 128`); bidirectional attention inside the draft mask block attending to committed KV prefix
- **FFN / Shortcut Latent MXFP4 MoE**: clamped ReLU^2 (`clamp_scale = 16.0`) dense FFN blocks, attention-only GDP blocks, and `512 x top-10` Shortcut Latent MXFP4 MoE blocks (block-shared `Ke` expert routing + `rho^eta` renormalization during drafting)
- **Built-in GGUF `tekken-num3` BPE tokenizer** & automatic `mask_token_id` resolution

## Pipeline Steps

### 1. Smoke & Parity Verification

```bash
# Synthetic 4-block + MXFP4/Q8_0 dequant + LoRA grad + PEFT roundtrip check
python3 tools/solospec_nano/train_nano_solospec.py --smoke-test
python3 tools/solospec_nano/train_nano_litetree.py --smoke-test

# 2-layer real GGUF check (blk.0 Dense GDP + blk.3 DSA+MoE)
python3 tools/solospec_nano/train_nano_solospec.py --gguf-smoke /path/to/NemoChonk-Nano.gguf

# Greedy parity check against a running Annul Nano server
python3 tools/solospec_nano/train_nano_solospec.py \
  --gguf /path/to/NemoChonk-Nano.gguf \
  --parity-url http://127.0.0.1:28100 \
  --parity-only
```

### 2. Polite On-Policy Rollout Collection

```bash
python3 tools/solospec_nano/collect_nano_rollouts.py \
  --base-url http://127.0.0.1:28100 \
  --model mistral5-nano \
  --out-dir /path/to/solospec-nano-work \
  --concurrency 2
```

### 3. SoloSpec LoRA Adapter Training

```bash
python3 tools/solospec_nano/train_nano_solospec.py \
  --gguf /path/to/NemoChonk-Nano.gguf \
  --rollouts /path/to/solospec-nano-work/rollouts.jsonl \
  --val-prompts /path/to/solospec-nano-work/val_prompts.jsonl \
  --out-dir /path/to/solospec-nano-work/run \
  --draft-layers strided20 \
  --rank 64 --alpha 128 \
  --block-size 8 --verify-nodes 6 \
  --total-opt-steps 200 --grad-accum 4
```

### 4. LiteTree 2-Gram Head Training

```bash
python3 tools/solospec_nano/train_nano_litetree.py \
  --gguf /path/to/NemoChonk-Nano.gguf \
  --rollouts /path/to/solospec-nano-work/rollouts.jsonl \
  --val-prompts /path/to/solospec-nano-work/val_prompts.jsonl \
  --adapter-dir /path/to/solospec-nano-work/run/adapter \
  --out-path /path/to/solospec-nano-work/run/adapter/litetree.safetensors \
  --val-prefill-cache /path/to/solospec-nano-work/run/val_prefill_n12.pt \
  --update-solospec-config
```

## Exported Artifact Format

The output `adapter/` directory contains:
- `adapter_model.safetensors` (PEFT BF16 `model.layers.<L>.self_attn.<proj>.lora_{A,B}.weight`)
- `adapter_config.json`
- `solospec_config.json` (`architecture="nemochonk"`, `draft_layer_ids`, `mask_token_id`, `block_size`, `verify_nodes`, metrics)
- `litetree.safetensors` & `litetree.json`

## Hygiene Check

```bash
python3 tools/ci/apache_hygiene_check.py --paths tools/solospec_nano
```
