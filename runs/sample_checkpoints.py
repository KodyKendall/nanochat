"""Compare base-model checkpoints on the same prompts (runs fine on Mac MPS, inference only).
Usage: python -m runs.sample_checkpoints [steps...]"""
import sys, torch
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine

steps = [int(s) for s in sys.argv[1:]] or [504, 1512, 2520]
device = "mps" if torch.backends.mps.is_available() else "cpu"
prompts = ["The capital of France is", "The chemical symbol of gold is",
           "If yesterday was Friday, then tomorrow will be", "My favorite programming language is"]
for step in steps:
    model, tok, meta = load_model("base", torch.device(device), phase="eval", model_tag="d12", step=step)
    eng = Engine(model, tok)
    print(f"\n===== step {step} =====")
    for p in prompts:
        ids = tok.encode(p, prepend=tok.get_bos_token_id())
        out, _ = eng.generate_batch(ids, num_samples=1, max_tokens=24, temperature=0.0)
        print(repr(tok.decode(out[0][len(ids):]))[:140].join([p + " ->", ""]))
    del model, eng
