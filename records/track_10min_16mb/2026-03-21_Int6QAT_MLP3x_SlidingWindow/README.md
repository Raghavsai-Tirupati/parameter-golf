# Int6 QAT + MLP3x + Sliding Window Eval

**val_bpb: TODO** (mean of 3 seeds, sliding window stride=64, post int6+zstd-22 quantization roundtrip)

## Key Techniques

### 1. Int6 Quantization-Aware Training (STE)
All 2D block weight matrices are fake-quantized to int6 ([-31, 31]) during every forward pass via Straight-Through Estimator. The model learns weight distributions robust to post-training quantization, eliminating the quantization penalty. Tied embedding kept in fp16 (not quantized).

### 2. 3x MLP Expansion
MLP hidden dimension increased from 1024 (2x) to 1536 (3x), enabled by the byte savings from int6+zstd compression. Largest single contributor to improvement over baseline.

### 3. Sliding Window Evaluation (stride=64)
Overlapping evaluation windows with stride 64 and full 1024-token context. Each scored token gets 960+ tokens of preceding context, improving BPB by ~0.032 with zero artifact cost.

## Architecture
- 9 transformer blocks, 512 model dim, 8 attention heads, 4 KV heads (GQA)
- RoPE, ReLU^2 MLP (3x expansion, hidden=1536)
- Tied embeddings with 1024 BPE vocabulary
- U-Net skip connections (4 encoder + 5 decoder layers)

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| num_layers | 9 |
| model_dim | 512 |
| mlp_mult | 3 (hidden=1536) |
| train_seq_len | 1024 |
| train_batch_tokens | 524,288 |
| warmdown_iters | 3000 |
| matrix_lr | 0.02 |
| scalar_lr | 0.02 |
| tied_embed_lr | 0.03 |
| muon_momentum | 0.99 (warmup from 0.92 over 1500 steps) |
| grad_clip_norm | 0.3 |
| eval_stride | 64 |
| compressor | zstd (level 22) |

## Multi-Seed Results

| Seed | val_loss | val_bpb | Artifact |
|------|----------|---------|----------|
| 1337 | TODO | TODO | TODO |
| 42 | TODO | TODO | TODO |
| 7 | TODO | TODO | TODO |
| **Mean** | **TODO** | **TODO** | |

## Run Command

```bash
pip install zstandard

RUN_ID=submission \
SEED=1337 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

All parameters are set as defaults in `train_gpt.py`. No env vars needed beyond SEED.

## Hardware

8x NVIDIA H100 80GB HBM3 SXM (RunPod).
