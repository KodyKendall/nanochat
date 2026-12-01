# Lab Notes: Training an LLM from Scratch (nanochat on DGX Spark)

Goal: learn the full LLM pipeline by training models from scratch, working toward a small model specialized for Ruby on Rails and LlamaBot tool calls (read_file / write_file / edit_file).

Hardware: DGX Spark `spark-2` (NVIDIA GB10, sm_121, 121 GiB unified memory, aarch64, CUDA 13.0, driver 580). Editing on an M4 Pro MacBook (48 GB).
Code: fork of karpathy/nanochat at github.com/KodyKendall/nanochat (Mac: `~/SoftEngineering/nanochat`, Spark: `~/nanochat`).

---

## 2026-11-29: Setup and first baseline run

### Mac smoke test (MPS): partial success, then the laptop crashed
- `runs/mac_smoke.sh`: d6 model, 1000 pretraining steps at ~25k tok/s on MPS, 10.3 min.
- Pretraining worked: **val bpb 1.38**. Samples were grammatical nonsense ("The capital of France is a country where the country is the country's largest country…").
- SFT broke: loss went **NaN by step 4** on MPS. Memory then grew until macOS ran out of swap (only ~20 GB of disk was free), and the laptop crashed.
- **Lesson:** don't train on the Mac. Use it as the editor and run everything on the Spark, detached (`setsid nohup`).

### Getting nanochat to run fast on the GB10 (Blackwell, sm_121)
| Problem | Symptom | Fix |
|---|---|---|
| Flash Attention 3 loaded on Blackwell | Dynamo/FakeTensor error in `flash_attn3.fwd` | `nanochat/flash_attention.py`: only load FA3 when compute capability major is 8 or 9; otherwise fall back to SDPA. This is an upstream bug: the code's comment says Blackwell should fall back, but the check didn't. |
| SDPA has no sliding window | Warning: "GPU utilization will be terrible" | `--window-pattern=L` (full attention on every layer) |
| `~/.triton/cache` owned by root (left by a vLLM container) | PermissionError | `TRITON_CACHE_DIR=~/nanochat/.triton_cache` |
| Triton's bundled ptxas (CUDA 12.8) doesn't know sm_121 | `PTXASError: Internal Triton PTX codegen error` | `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas` (CUDA 13.0) |
| **PyTorch cu128 build is slow on GB10** | Training at 14.7k tok/s | **Switch to the cu130 index** in `pyproject.toml` |

**The key measurement: bf16 matmul throughput on GB10**
| PyTorch build | matmul 4096 | matmul 8192 | d12 training |
|---|---|---|---|
| 2.9.1+cu128 | 12.0 TFLOPS | 10.9 TFLOPS | 14.7k tok/s (35.6 s/step) |
| 2.9.1+cu130 | 61.4 TFLOPS | 64.1 TFLOPS | **44.2k tok/s (11.9 s/step)** |

Training reaches ~39 TFLOPS on cu130, about 60% of the measured matmul peak. Loss curves were identical across the two builds (same seed).

SDPA attention backends on GB10 (B=32, H=6, T=2048, D=128, causal): cuDNN 2.4 ms, Flash 2.7 ms, mem-efficient 6.2 ms, math 207.7 ms.

### Tokenizer (BPE, 32,768 vocab, trained on 2B chars of ClimbMix)
- BPE is a counting algorithm, not gradient descent: it repeatedly merges the most frequent adjacent pair of tokens. It takes seconds to minutes on CPU.
- Compared with GPT-4's tokenizer: about the same on general web text (-2%), but **-28.5% on code** (it needs 28.5% more tokens).
- Rails snippet test: English 4.7 chars/token, Rails model file 3.3, ERB 2.2. `has_many` → ` has`|`_`|`many`; `:destroy` → 5 tokens; `<%=` → 3 tokens in every tag.
- This motivates a Rails tokenizer for the next run. Changing the tokenizer means pretraining from scratch, and runs must be compared on **bits per byte (bpb)**, not loss.

### Model: nanochat d12
- 12 layers, d_model 768, 6 heads × 128 dims (no GQA), MLP 3072 with ReLU², RoPE, QK-norm, RMSNorm without learnable parameters, no biases, untied embeddings, learned residual/x0 lambdas, value embeddings.
- Parameters: **286.3M total**. Transformer matrices 84.9M, lm_head 25.2M, wte 25.2M, value embeddings 151.0M (lookup tables, nearly no compute), 50 scalars. About 110M "scaling" parameters set the data budget.
- Optimizer: Muon for the matrices, AdamW for embeddings and scalars.
- ~8.9e8 FLOPs per token.

### Run 1: d12 general baseline (overnight, started 2026-11-29 17:56 MST)
- Data: ClimbMix (karpathy/climbmix-400b-shuffle), 170 shards downloaded, ~1.32B training tokens (12 tokens per scaling parameter). General web text with very little code. **Practice baseline only.**
- Config: `--depth=12 --window-pattern=L`, batch 524,288 tokens (32 × 2048 × 8 gradient accumulation steps), 2,520 steps, checkpoints every 504 steps (20%), val every 250 steps, CORE at 1260 and at the end.
- Pipeline: `runs/spark_d12_overnight.sh` (pretrain → base_eval → SFT → chat_eval → restart qwen38 on EXIT). Logs are in `~/nanochat/runs_d12/` on the Spark.
- Peak memory 28.8 GB. GPU 77–82°C, ~80–85 W, ~2.4 GHz, no thermal throttling recorded.

| Step | Train loss | Val bpb | Notes |
|---|---|---|---|
| 0 | 10.40 | 3.167 | |
| 56 | 5.61 | | |
| 250 | | 1.094 | |
| 500 | | 1.004 | |
| 734 | 3.21 | | |
| 2000 | | 0.867 | |
| 2250 | | 0.854 | |
| 2500 | | 0.844 | |
| **2520** | | **0.8435** | **CORE 0.1497** (in-training) |

**Results (finished 2026-11-30 02:30, 495.9 min of training):**
- Final val bpb **0.8435** (Mac d6 smoke test: 1.38). Base eval CORE **0.1474**; for example coqa 0.174, boolq 0.563 (below its 0.625 chance baseline), bigbench language ID 0.255.
- GPU: 1,520 temperature readings, max **83°C**, **zero thermal-slowdown events**.
- All 5 checkpoints saved (504 / 1008 / 1512 / 2016 / 2520).
- **SFT did not finish:** it reached step 800 of ~933 (85.7%, loss ~1.15) and hit the pipeline's 3 h `timeout`. That was my mistake: the cap was too short, because SFT runs at the same 11.8 s/step as pretraining. nanochat's SFT only saves at the end, so no SFT checkpoint was written, and chat_eval then failed (exit 1). Fix for next time: `--save-every` on SFT plus a ~4 h cap, or fewer iterations.
- Qwen was restarted automatically at 06:38 and answered on :8000 at 06:42; smoke test OK. Total Qwen downtime ≈ 13 h.

**Samples across checkpoints** (greedy, 24 tokens, run on the Mac with `runs/sample_checkpoints.py`; checkpoints copied to `~/.cache/nanochat/base_checkpoints/d12`):

| Prompt | Step 504 (20%) | Step 1512 (60%) | Step 2520 (final) |
|---|---|---|---|
| The capital of France is | "the capital of the world…" | "the city of Paris, which is the capital of the world" | "**Paris**, which is the capital of the world" |
| The chemical symbol of gold is | "gold. It is a chemical element with the symbol gold" | "**Au**, and it is the most abundant element in the universe" | "**Au**. It is a soft, silvery-white metal…" |
| If yesterday was Friday, then tomorrow will be | "the day of the week…" | "Friday." | "Friday." (repeats the prompt) |
| My favorite programming language is | "Java. Java is a Java programming language…" | "C++. It's a language that's been around…" | "C++. It's a language that's been around…" |

You can watch facts appear (Paris, Au), confident hallucination ("most abundant element in the universe", "silvery-white"), no reasoning yet (the Friday question), and repetition loops under greedy decoding. These are classic small base-model behaviors.

**SFT rerun:** started 2026-11-30 17:43 (`runs/spark_d12_sft.sh`, 5 h cap, eval-tokens 10×524288). Qwen was stopped at 17:42.

_(To be filled in: SFT results, chat_eval.)_

### 2026-11-30: d12 checkpoints running in smol-lab (MLX)

Ported nanochat's GPT to MLX (`smol-lab/smol_lab/nanochat_mlx.py`) and wrote a converter (`smol-lab/tools/convert_nanochat.py`, run with nanochat's venv plus `uv run --with tokenizers`). Steps 504 / 1512 / 2520 now live in `~/models/nanochat-d12-step*` (bf16, ~0.57 GB each) and appear in smol-lab as family "nanochat-d12 (yours)": `nanochat-d12-step504`, `nanochat-d12-step1512`, `nanochat-d12`.

- **Tokenizer:** the tiktoken BPE was rebuilt as a Hugging Face tokenizer (32,503 merges + 9 specials). It matched tiktoken exactly on 406 texts, including 400 ClimbMix documents.
- **Parity with PyTorch** (fp32 CPU reference vs. MLX bf16, 3 prompts × 3 checkpoints): top-1 prediction identical at every position, mean loss within 0.01 nats (e.g. 2.5173 vs 2.5077), top-5 log-prob difference at most 0.18. Token-by-token decoding with the KV cache matches the full forward pass to within 0.2 logits.
- **Things that had to match exactly:** rotary embeddings rotate by −θ (MLX `rope(scale=-1)`). RMSNorm epsilon is the dtype's machine epsilon (2⁻⁷ in bf16). The smear step needs the previous token's id, so layer 0's KV cache also stores token ids. Every prompt is prefixed with `<|bos|>`: without it the logit lens predicted " is" for "The capital of France is"; with it, " Paris".
- **Logit lens, final checkpoint, "The capital of France is":** the top guess goes through " not" / " now" (layers 0–5), " Singapore" (7–8) and " France" (9), then " Paris" from layer 10 on.
- **Speed on the Mac:** ~220–270 tok/s decode.

---

## Open questions and next experiments
- Rails data mix: The Stack v2 (Ruby, ERB, JS, HTML, CSS, SQL, YAML), Rails repos, Stack Exchange `ruby-on-rails`, plus FineWeb-Edu and FineMath. Retrain the tokenizer on it and add LlamaBot tool tokens.
- Controlled comparison: same d12 and same compute, general vs. Rails tokenizer, compared on bpb on held-out Rails code.
- Catastrophic forgetting: blend data rather than training on it in sequence; replay 20–30% general data in mid-training/SFT; track general and Rails evals side by side.
- MoE (upstream has `moe` / `moe3` branches): a 1B-total / ~100M-active model.
- Upstream PR: the FA3-on-Blackwell fix.
