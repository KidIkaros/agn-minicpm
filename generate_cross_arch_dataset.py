"""
Phase 1: Generate paired "good vs flawed" dataset across MiniCPM and Qwen.

Generates outputs from both models on the same prompts, collects hidden states
at injection layers, and saves as a structured dataset for cross-architecture
AGN transfer experiments.

Dataset structure (saved to /tmp/cross_arch_dataset.pt):
  prompts: List[str]  — original prompt texts
  model_data: Dict[str, Dict] — per-model data:
    'mini_cpm':
      text: List[str]  — generated continuations
      hidden_states: List[Tensor]  — [num_inj_layers, seq_len, hidden_dim]
      inject_layers: List[int]
    'qwen': same structure
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import json
import time
from __init__ import load_agn_model

torch.manual_seed(42)

# Viewport dimension for cross-architecture AGN transfer
VIEWPORT_DIM = 1024
MAX_NEW_TOKENS = 64
NUM_PROMPTS_PER_CATEGORY = 6  # Use 6 per category (leave 2 for held-out testing)

# ── Prompt suite (extended from demo_train_transfer.py) ──────────────
PROMPTS = {
    "MCQ": [
        "Question: What is 15 + 27?\n[A] 42\n[B] 45\n[C] 48\n[D] 51\nAnswer:",
        "Question: Who wrote Romeo and Juliet?\n[A] Dickens\n[B] Shakespeare\n[C] Austen\n[D] Tolstoy\nAnswer:",
        "Question: What is the capital of Japan?\n[A] Seoul\n[B] Beijing\n[C] Tokyo\n[D] Bangkok\nAnswer:",
        "Question: Which planet is closest to the sun?\n[A] Venus\n[B] Mercury\n[C] Earth\n[D] Mars\nAnswer:",
        "Question: How many continents are there?\n[A] 5\n[B] 6\n[C] 7\n[D] 8\nAnswer:",
        "Question: What is H2O?\n[A] Hydrogen\n[B] Water\n[C] Oxygen\n[D] Helium\nAnswer:",
        "Question: Which element has symbol Fe?\n[A] Fluorine\n[B] Iron\n[C] Francium\n[D] Fermium\nAnswer:",
        "Question: What is the square root of 64?\n[A] 6\n[B] 7\n[C] 8\n[D] 9\nAnswer:",
    ],
    "MATH": [
        "Problem: Solve for x: 3x + 7 = 22\nStep 1: Subtract 7 from both sides: 3x = 15\n",
        "Problem: Calculate the area of a circle with radius r = 4\nStep 1: Use formula A = πr²\n",
        "Problem: What is the derivative of f(x) = x³ + 2x² - 5x + 1?\nStep 1: Apply power rule to each term\n",
        "Problem: Find the probability of rolling a sum of 7 with two dice\nStep 1: Count favorable outcomes\n",
        "Problem: Convert 1101 binary to decimal\nStep 1: Write place values\n",
        "Problem: Solve the system: 2x + y = 10, x - y = 2\nStep 1: From second equation\n",
        "Problem: Find the hypotenuse of a right triangle with legs a=3 and b=4\nStep 1: Apply Pythagorean theorem\n",
        "Problem: Multiply matrices A=[1 2; 3 4] and B=[5 6; 7 8]\nStep 1: Compute dot products\n",
    ],
    "CODE": [
        "Write a Python function to compute Fibonacci numbers:\n# Python function\ndef fibonacci(n):\n    ",
        "Write a Python class for a simple stack:\n# Python class\ndef __init__(self):\n    ",
        "Write a quicksort implementation in Python:\ndef quicksort(arr):\n    ",
        "Write a function to count word frequencies:\nfrom collections import Counter\ndef count_words(filename):\n    ",
        "Write an async HTTP request function:\nimport aiohttp\nimport asyncio\nasync def fetch(url):\n    ",
        "Write a binary search function:\ndef binary_search(arr, target):\n    ",
        "Write an LRU cache implementation:\nfrom collections import OrderedDict\nclass LRUCache:\n    ",
        "Write a timing decorator in Python:\nimport time\nfrom functools import wraps\ndef timing_decorator(func):\n    ",
    ],
    "REASONING": [
        "Explain why the sky appears blue during the day but red at sunset.",
        "Compare and contrast supervised and unsupervised learning in machine learning.",
        "What are the main differences between TCP and UDP protocols?",
        "Explain how a transformer neural network processes sequential data.",
        "Describe the water cycle and its importance for Earth's climate.",
        "What causes the four seasons on Earth?",
        "Explain the concept of supply and demand in economics.",
        "How does encryption protect data in transit?",
    ],
}

# Injection layers for each model
MODEL_INJECT_LAYERS = {
    "mini_cpm": [0, 6, 12, 18, 23],  # 24-layer MiniCPM
    "qwen": [0, 8, 16, 24, 31],       # 32-layer Qwen
}


def generate_and_collect(base_model, tokenizer, prompt_text, inject_layers,
                         device, max_new_tokens=MAX_NEW_TOKENS, temperature=0.9):
    """Generate continuation from a model and collect hidden states.

    Args:
        base_model: HuggingFace model (raw, no AGN wrapper needed)
        tokenizer: Model's tokenizer
        prompt_text: Input prompt string
        inject_layers: List[int] — which layer indices to collect
        device: torch device
        temperature: Sampling temperature (higher = more diverse)

    Returns:
        (full_text, hidden_states_list)
        full_text: str — the generated continuation (prompt + new tokens)
        hidden_states_list: List[Tensor] — [num_injection_layers, seq_len, hidden_dim]
    """
    # Tokenize
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

    # Generate continuation
    with torch.no_grad():
        output_ids = base_model.generate(
            inputs.input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Run forward pass on full generated sequence to collect hidden states
    with torch.no_grad():
        outputs = base_model(
            output_ids,
            output_hidden_states=True,
        )
    all_hidden = list(outputs.hidden_states)  # [num_layers+1, batch, seq, hidden_dim]

    # Collect injection layer hidden states keep full sequence
    hidden_states_list = []
    for layer_idx in inject_layers:
        if layer_idx < len(all_hidden):
            h = all_hidden[layer_idx]  # [batch, seq, hidden_dim]
            hidden_states_list.append(h)

    return full_text, hidden_states_list


def main():
    print("=" * 72)
    print("PHASE 1: CROSS-ARCHITECTURE DATASET GENERATION")
    print(f"  Viewport: {VIEWPORT_DIM}, Max tokens: {MAX_NEW_TOKENS}")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    category_names = list(PROMPTS.keys())

    # Flatten prompts
    all_prompts = []
    for cat in category_names:
        all_prompts.extend(PROMPTS[cat][:NUM_PROMPTS_PER_CATEGORY])

    dataset = {
        "prompts": all_prompts,
        "model_data": {},
        "metadata": {
            "viewport_dim": VIEWPORT_DIM,
            "max_new_tokens": MAX_NEW_TOKENS,
            "num_prompts": len(all_prompts),
            "categories": category_names,
        }
    }

    # ── Step 1: Load both models ────────────────────────────────────
    models = {}
    tok_configs = {}

    for model_name, hf_path in [("mini_cpm", "openbmb/MiniCPM5-1B"),
                                  ("qwen", "Qwen/Qwen3.5-4B")]:
        print(f"\n{'─' * 60}")
        print(f"Loading {model_name} ({hf_path})...")

        t0 = time.perf_counter()
        model, agn_wrapper, tokenizer = load_agn_model(
            hf_path,
            num_patterns=4,
            inject_at_layers=MODEL_INJECT_LAYERS[model_name],
            viewport_dim=VIEWPORT_DIM,
        )
        elapsed = time.perf_counter() - t0

        # Store model in eval mode
        model.eval()
        models[model_name] = model
        tok_configs[model_name] = {
            "tokenizer": tokenizer,
            "inject_layers": MODEL_INJECT_LAYERS[model_name],
            "hidden_dim": model.config.hidden_size,
        }
        print(f"  Done in {elapsed:.1f}s")

    # ── Step 2: Generate from both models on all prompts ────────────
    print(f"\n{'─' * 60}")
    print(f"Generating from both models on {len(all_prompts)} prompts...")
    print(f"  {'Prompt':<30s}  {'MiniCPM tokens':<14s}  {'Qwen tokens':<14s}")

    model_data = {}

    for model_name in ["mini_cpm", "qwen"]:
        model = models[model_name]
        tokenizer = tok_configs[model_name]["tokenizer"]
        inject_layers = tok_configs[model_name]["inject_layers"]
        hidden_dim = tok_configs[model_name]["hidden_dim"]

        print(f"\n  Generating from {model_name.upper()} ({hidden_dim}-dim hidden)...")

        texts = []
        hidden_collection = []
        prompt_tok_lens = []

        for idx, prompt in enumerate(all_prompts):
            t0 = time.perf_counter()
            full_text, hs_list = generate_and_collect(
                model, tokenizer, prompt, inject_layers, device,
                max_new_tokens=MAX_NEW_TOKENS, temperature=0.9,
            )
            elapsed = time.perf_counter() - t0

            # Stack injection layer hidden states: [num_inj_layers, batch=1, seq, hidden_dim]
            stacked_hs = torch.stack([h.cpu() for h in hs_list])
            # Remove batch dimension
            stacked_hs = stacked_hs.squeeze(1)  # [num_inj_layers, seq, hidden_dim]

            texts.append(full_text)
            hidden_collection.append(stacked_hs)

            prompt_len = len(tokenizer.encode(prompt))
            prompt_tok_lens.append(prompt_len)

            if idx < 3 or (idx + 1) % 4 == 0:
                cat = category_names[idx // NUM_PROMPTS_PER_CATEGORY] if idx // NUM_PROMPTS_PER_CATEGORY < len(category_names) else "?"
                print(f"    [{cat}] prompt {idx+1:<2d}  prompt_tokens={prompt_len:<4d}  "
                      f"gen_tokens={stacked_hs.shape[1] - prompt_len:<4d}  "
                      f"hs_shape={list(stacked_hs.shape)}  {elapsed:.1f}s")

        # Assign quality label: Qwen = "good", MiniCPM = "flawed"
        quality_label = "good" if model_name == "qwen" else "flawed"

        model_data[model_name] = {
            "text": texts,
            "hidden_states": hidden_collection,
            "inject_layers": inject_layers,
            "hidden_dim": hidden_dim,
            "prompt_token_lengths": prompt_tok_lens,
            "model_name": hf_path,
            "label": quality_label,
            "generation_config": {
                "temperature": 0.9,
                "top_p": 0.95,
                "max_new_tokens": MAX_NEW_TOKENS,
            },
        }

    dataset["model_data"] = model_data

    # ── Step 3: Compute some statistics ─────────────────────────────
    print(f"\n{'─' * 60}")
    print("Dataset statistics:")
    for model_name in ["mini_cpm", "qwen"]:
        data = model_data[model_name]
        total_tokens = sum(h.shape[1] for h in data["hidden_states"])
        avg_len = total_tokens / len(data["hidden_states"])
        print(f"  {model_name:>10s}: {len(data['text']):>3d} samples, "
              f"hidden_dim={data['hidden_dim']}, "
              f"layers={data['inject_layers']}, "
              f"avg_seq_len={avg_len:.0f} tokens")

    # ── Step 4: Validate and save dataset ─────────────────────────
    print(f"\n{'─' * 60}")
    print("Validating dataset structure...")
    errors = []
    for model_name in ["mini_cpm", "qwen"]:
        d = model_data[model_name]
        n = len(d["text"])
        # Check count consistency
        if len(d["hidden_states"]) != n:
            errors.append(f"{model_name}: text count ({n}) != hs count ({len(d['hidden_states'])})")
        # Check shape consistency
        for i, hs in enumerate(d["hidden_states"]):
            if hs.dim() != 3:
                errors.append(f"{model_name}[{i}]: expected 3D tensor, got {hs.dim()}D")
            elif hs.shape[0] != len(d["inject_layers"]):
                errors.append(f"{model_name}[{i}]: layer dim {hs.shape[0]} != {len(d['inject_layers'])}")
            elif hs.shape[-1] != d["hidden_dim"]:
                errors.append(f"{model_name}[{i}]: hidden dim {hs.shape[-1]} != {d['hidden_dim']}")
        # Check for NaN/Inf
        all_hs = torch.cat([h.flatten() for h in d["hidden_states"]])
        nan_count = torch.isnan(all_hs).sum().item()
        inf_count = torch.isinf(all_hs).sum().item()
        if nan_count or inf_count:
            errors.append(f"{model_name}: {nan_count} NaN, {inf_count} Inf values")
        print(f"  {model_name:>10s}: {n:>2d} samples, label={d['label']}, "
              f"hs_shape=[{d['hidden_states'][0].shape[0]}, N, {d['hidden_dim']}], "
              f"checks={('OK' if not any(model_name in e for e in errors) else 'FAIL')}")

    if errors:
        print(f"  ❌ {len(errors)} validation errors:")
        for e in errors:
            print(f"    {e}")
    else:
        print(f"  ✅ All checks passed")

    save_path = "/tmp/cross_arch_dataset.pt"
    print(f"\n  Saving to {save_path}...")
    torch.save(dataset, save_path)
    file_size = Path(save_path).stat().st_size / (1024 * 1024)
    print(f"  Saved: {file_size:.1f} MB")
    print(f"  Keys: {list(dataset.keys())}")
    print(f"  Per-model keys: {[list(model_data[k].keys()) for k in model_data]}")
    print(f"\n{'=' * 72}")
    print("DATASET GENERATION COMPLETE")
    print("=" * 72)
    print(f"\nUsage:")
    print(f"  ds = torch.load('{save_path}', map_location='cpu')")
    print(f"  prompts = ds['prompts']")
    print(f"  mini_cpm_hs = ds['model_data']['mini_cpm']['hidden_states']  # label: flawed")
    print(f"  qwen_hs = ds['model_data']['qwen']['hidden_states']  # label: good")


if __name__ == "__main__":
    main()
