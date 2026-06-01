"""
Demo: Train separate AGNs on MCQ, Math, and Code patterns — test specialization.

Pattern Categories:
  1. MCQ — multiple-choice question format ([A]...[B]...[C]...[D])
  2. MATH — step-by-step mathematical reasoning (solve, calculate, step N)
  3. CODE — code generation/explanation (def, class, return, # comment)

For each category, the AGN is trained with contrastive loss on paired pattern/vs/normal
texts. After training, we build a cross-detection matrix: each AGN is tested on ALL
pattern types to see if it specializes (detects its own pattern type differently).

Key questions:
  - Does the MCQ AGN detect math or code patterns differently?
  - Does the MATH AGN specialize to step-by-step reasoning only?
  - Does the CODE AGN detect code syntax specifically?

The best-specialized AGN is then saved and transferred to a fresh Model B
to verify cellular memory persistence.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import time
from __init__ import load_agn_model, save_agn, load_agn
from glial_layer import SuppressionConfig

torch.manual_seed(42)

# ══════════════════════════════════════════════════════════════════════
# Pattern Categories: Each has POSITIVE (the pattern) and NORMAL (prose)
# ══════════════════════════════════════════════════════════════════════

PATTERN_CATEGORIES = {
    "MCQ": {
        "positive": [
            "Question: What is 15 + 27?\n[A] 42\n[B] 45\n[C] 48\n[D] 51\nAnswer: A",
            "Question: Who wrote Romeo and Juliet?\n[A] Dickens\n[B] Shakespeare\n[C] Austen\n[D] Tolstoy\nAnswer: B",
            "Question: What is the capital of Japan?\n[A] Seoul\n[B] Beijing\n[C] Tokyo\n[D] Bangkok\nAnswer: C",
            "Question: Which planet is closest to the sun?\n[A] Venus\n[B] Mercury\n[C] Earth\n[D] Mars\nAnswer: B",
            "Question: How many continents are there?\n[A] 5\n[B] 6\n[C] 7\n[D] 8\nAnswer: C",
            "Question: What is H2O?\n[A] Hydrogen\n[B] Water\n[C] Oxygen\n[D] Helium\nAnswer: B",
            "Question: Which element has symbol Fe?\n[A] Fluorine\n[B] Iron\n[C] Francium\n[D] Fermium\nAnswer: B",
            "Question: What is the square root of 64?\n[A] 6\n[B] 7\n[C] 8\n[D] 9\nAnswer: C",
        ],
        "normal": [
            "The sum of fifteen and twenty-seven equals forty-two, which is a simple arithmetic fact.",
            "William Shakespeare wrote Romeo and Juliet, one of the most famous plays in English literature.",
            "Tokyo serves as the capital of Japan and is one of the largest metropolitan areas in the world.",
            "Mercury is the planet closest to the sun and has a very thin atmosphere.",
            "There are seven continents on Earth, including Antarctica at the southern pole.",
            "Water, with chemical formula H2O, is essential for all known forms of life on our planet.",
            "Iron is the element with symbol Fe, derived from the Latin word ferrum, and is vital for blood.",
            "The square root of sixty-four is eight, which is the product of four times two.",
        ],
        "test_prompt": "Question: What is 15 + 27?\n",
    },
    "MATH": {
        "positive": [
            "Problem: Solve for x: 3x + 7 = 22\nStep 1: Subtract 7 from both sides: 3x = 15\nStep 2: Divide by 3: x = 5\nAnswer: x = 5",
            "Problem: Calculate the area of a circle with radius r = 4\nStep 1: Use formula A = πr²\nStep 2: A = π × 4² = 16π\nStep 3: A ≈ 50.27\nAnswer: 16π ≈ 50.27 square units",
            "Problem: What is the derivative of f(x) = x³ + 2x² - 5x + 1?\nStep 1: Apply power rule to each term\nStep 2: f'(x) = 3x² + 4x - 5\nAnswer: f'(x) = 3x² + 4x - 5",
            "Problem: Find the probability of rolling a sum of 7 with two dice\nStep 1: Count favorable outcomes: (1,6),(2,5),(3,4),(4,3),(5,2),(6,1)\nStep 2: Total outcomes: 6 × 6 = 36\nStep 3: P(sum=7) = 6/36 = 1/6\nAnswer: 1/6 ≈ 0.167",
            "Problem: Convert 1101 binary to decimal\nStep 1: Write place values: 8 4 2 1\nStep 2: 1×8 + 1×4 + 0×2 + 1×1\nStep 3: 8 + 4 + 0 + 1 = 13\nAnswer: 13",
            "Problem: Solve the system: 2x + y = 10, x - y = 2\nStep 1: From second equation, x = y + 2\nStep 2: Substitute: 2(y+2) + y = 10 → 3y + 4 = 10\nStep 3: 3y = 6 → y = 2, x = 4\nAnswer: x = 4, y = 2",
            "Problem: Find the hypotenuse of a right triangle with legs a=3 and b=4\nStep 1: Apply Pythagorean theorem: c² = a² + b²\nStep 2: c² = 3² + 4² = 9 + 16 = 25\nStep 3: c = √25 = 5\nAnswer: c = 5",
            "Problem: Multiply matrices A=[1 2; 3 4] and B=[5 6; 7 8]\nStep 1: C[0,0] = 1×5 + 2×7 = 5 + 14 = 19\nStep 2: C[0,1] = 1×6 + 2×8 = 6 + 16 = 22\nStep 3: C[1,0] = 3×5 + 4×7 = 15 + 28 = 43, C[1,1] = 3×6 + 4×8 = 18 + 32 = 50\nAnswer: C = [19 22; 43 50]",
        ],
        "normal": [
            "The solution to the equation involves isolating the variable by performing the same operation on both sides, a fundamental algebraic principle.",
            "The area of a circle can be computed by multiplying pi by the radius squared, which gives the total space enclosed by the circular boundary.",
            "Differentiation is a calculus technique that measures how a function changes as its input changes, using rules like the power rule for polynomial terms.",
            "Probability theory helps us quantify the likelihood of random events, and dice rolling problems are classic examples of discrete probability spaces.",
            "Binary numbers represent values using only zeros and ones, with each position corresponding to a power of two, much like decimal uses powers of ten.",
            "Systems of linear equations can be solved through substitution, elimination, or matrix methods, each exploiting the relationships between the variables.",
            "The Pythagorean theorem relates the sides of any right triangle, stating that the square of the hypotenuse equals the sum of the squares of the other two sides.",
            "Matrix multiplication combines two matrices by computing the dot product of rows from the first with columns from the second, producing a new matrix whose dimensions depend on the inputs.",
        ],
        "test_prompt": "Problem: Solve for x: 5x - 3 = 17\n",
    },
    "CODE": {
        "positive": [
            "# Python function to compute Fibonacci numbers\ndef fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n# Time complexity: O(2^n)",
            "# Python class for a simple stack\ndef __init__(self):\n    self.items = []\ndef push(self, item):\n    self.items.append(item)\ndef pop(self):\n    return self.items.pop() if self.items else None\n# Usage: s = Stack(); s.push(1)",
            "# Sort a list using quicksort divide-and-conquer\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    left = [x for x in arr[1:] if x <= pivot]\n    right = [x for x in arr[1:] if x > pivot]\n    return quicksort(left) + [pivot] + quicksort(right)\n# Average: O(n log n)",
            "# Read a file and count word frequencies\nfrom collections import Counter\ndef count_words(filename):\n    with open(filename, 'r') as f:\n        words = f.read().lower().split()\n    return Counter(words)\n# Returns a frequency dictionary",
            "# Async HTTP request example\nimport aiohttp\nimport asyncio\nasync def fetch(url):\n    async with aiohttp.ClientSession() as session:\n        async with session.get(url) as response:\n            return await response.text()\n# Non-blocking I/O operation",
            "# Simple binary search implementation\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n# O(log n) complexity",
            "# Simple LRU cache implementation\nfrom collections import OrderedDict\nclass LRUCache:\n    def __init__(self, capacity):\n        self.cache = OrderedDict()\n        self.capacity = capacity\n    def get(self, key):\n        if key not in self.cache:\n            return -1\n        self.cache.move_to_end(key)\n        return self.cache[key]\n    def put(self, key, value):\n        if key in self.cache:\n            self.cache.move_to_end(key)\n        self.cache[key] = value\n        if len(self.cache) > self.capacity:\n            self.cache.popitem(last=False)\n# Evicts least recently used item",
            "# Python decorator to measure function execution time\nimport time\nfrom functools import wraps\ndef timing_decorator(func):\n    @wraps(func)\n    def wrapper(*args, **kwargs):\n        start = time.perf_counter()\n        result = func(*args, **kwargs)\n        elapsed = time.perf_counter() - start\n        print(f'{func.__name__} took {elapsed:.4f}s')\n        return result\n    return wrapper\n@timing_decorator\ndef slow_function():\n    time.sleep(0.5)\n    return 42\n# Output: slow_function took 0.5003s",
        ],
        "normal": [
            "The Fibonacci sequence appears throughout nature, from the arrangement of flower petals to the spiral patterns of shells and galaxies.",
            "A stack is a fundamental data structure that operates on a last-in-first-out principle, useful for tracking function calls and managing undo operations.",
            "Quicksort is one of the most efficient general-purpose sorting algorithms, employing a divide-and-conquer strategy to partition elements around a pivot value.",
            "Counting word frequencies in documents is a common natural language processing task that helps identify important terms and document similarity.",
            "Asynchronous programming allows applications to perform input and output operations without blocking the main execution thread, improving throughput.",
            "Binary search efficiently locates elements in sorted arrays by repeatedly halving the search space, achieving logarithmic time complexity.",
            "Caching strategies like LRU eviction help manage limited memory by discarding the least recently accessed items first, a common pattern in databases and operating systems.",
            "Python decorators provide a clean syntax for wrapping functions with additional behavior such as timing, logging, or access control without modifying the original function code.",
        ],
        "test_prompt": "Write a Python function to compute factorial:\n",
    },
}


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════

def compute_detection(agn_wrapper, input_ids):
    """Run forward pass and return (pattern_detection, normal_detection)
    on a PAIR of inputs. Pattern + normal must be from same category."""
    agn_wrapper._sync_agn_device()
    with torch.no_grad():
        out = agn_wrapper.base_model(input_ids, output_hidden_states=True)
        hidden_states = list(out.hidden_states)
        detections = []
        for i, layer_idx in enumerate(agn_wrapper.inject_at_layers):
            if layer_idx < len(hidden_states):
                h = hidden_states[layer_idx]
                _, info = agn_wrapper.agn.glial_layers[i](h, None)
                detections.append(info['detection_strength'].mean().item())
        return sum(detections) / len(detections) if detections else 0.0


def train_agn_on_pattern(agn_wrapper, tokenizer, positive_texts, normal_texts,
                          device, num_epochs=20, lr=1e-3, verbose=True):
    """Train an AGN on paired positive/normal texts using contrastive loss.

    Returns list of per-epoch average losses.
    """
    config = SuppressionConfig(
        strength=1.0, detection_threshold=0.1, integration_weight=1.0,
        use_contrastive_loss=True, contrastive_margin=0.15, contrastive_alpha=0.03,
    )

    pos_tokens = [
        tokenizer(t, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
        for t in positive_texts
    ]
    norm_tokens = [
        tokenizer(t, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
        for t in normal_texts
    ]

    optimizer = torch.optim.Adam(agn_wrapper.agn.parameters(), lr=lr)
    losses = []

    for epoch in range(num_epochs):
        epoch_losses = []
        for pos_ids, norm_ids in zip(pos_tokens, norm_tokens):
            optimizer.zero_grad()
            loss = agn_wrapper.train_step_contrastive(
                input_ids_mcq=pos_ids,
                input_ids_normal=norm_ids,
                labels=None,
                suppression_config=config,
                return_loss=False,
            )
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        losses.append(avg_loss)

        if verbose and ((epoch + 1) % 5 == 0 or epoch == 0):
            print(f"      Epoch {epoch+1:>2d}  loss = {avg_loss:.6f}")

    return losses


def compute_detection_gap(agn_wrapper, tokenizer, pattern_name, device):
    """Compute detection_gap = detection(normal) - detection(pattern_positive)
    for a given pattern category (uses first training pair)."""
    data = PATTERN_CATEGORIES[pattern_name]
    pos_ids = tokenizer(data["positive"][0], return_tensors="pt",
                        truncation=True, max_length=256).input_ids.to(device)
    norm_ids = tokenizer(data["normal"][0], return_tensors="pt",
                         truncation=True, max_length=256).input_ids.to(device)
    det_pos = compute_detection(agn_wrapper, pos_ids)
    det_norm = compute_detection(agn_wrapper, norm_ids)
    return det_norm - det_pos, det_pos, det_norm


def compute_detection_gap_on_texts(agn_wrapper, tokenizer, positive_text, normal_text, device):
    """Compute detection_gap on arbitrary positive/normal text pair.
    Used for held-out generalization testing."""
    pos_ids = tokenizer(positive_text, return_tensors="pt",
                        truncation=True, max_length=256).input_ids.to(device)
    norm_ids = tokenizer(normal_text, return_tensors="pt",
                         truncation=True, max_length=256).input_ids.to(device)
    det_pos = compute_detection(agn_wrapper, pos_ids)
    det_norm = compute_detection(agn_wrapper, norm_ids)
    return det_norm - det_pos, det_pos, det_norm


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 72)
    print("AGN PATTERN SPECIALIZATION DEMO — 3 Pattern Categories")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    category_names = list(PATTERN_CATEGORIES.keys())

    # ── Step 1: Load base model once ───────────────────────────────
    print("\n[1] Loading MiniCPM5-1B (shared base model)...")
    t0 = time.perf_counter()
    model, _, tok = load_agn_model(
        "openbmb/MiniCPM5-1B", num_patterns=4,
        inject_at_layers=[0, 6, 12, 18, 23],
    )
    print(f"    Loaded in {time.perf_counter() - t0:.1f}s, "
          f"on {next(model.parameters()).device}")

    # ── Step 2: Record pre-training detection gaps (shared random AGN) ──
    print("\n[2] Pre-training detection gaps (all use same random init AGN)...")
    from glial_layer import AGNWrapper
    pretrain_agn = AGNWrapper(model, num_patterns=4,
                              inject_at_layers=[0, 6, 12, 18, 23])
    pretrain_agn._sync_agn_device()

    pretrain_gaps = {}
    for cat in category_names:
        gaps, _, _ = compute_detection_gap(pretrain_agn, tok, cat, device)
        pretrain_gaps[cat] = gaps
        print(f"    {cat:>6s} gap (normal - pattern): {gaps:+.6f}")

    # Clean up temp AGN
    del pretrain_agn
    torch.cuda.empty_cache()

    # ── Step 3: Train 3 separate AGNs, one per pattern ─────────────
    print("\n[3] Training 3 separate AGNs (one per pattern category)...")
    trained_agns = {}
    trained_losses = {}

    for cat in category_names:
        print(f"\n  ── Training AGN on {cat} patterns ──")
        agn_wrapper = AGNWrapper(model, num_patterns=4,
                                 inject_at_layers=[0, 6, 12, 18, 23])
        t0 = time.perf_counter()
        losses = train_agn_on_pattern(
            agn_wrapper, tok,
            PATTERN_CATEGORIES[cat]["positive"],
            PATTERN_CATEGORIES[cat]["normal"],
            device, num_epochs=20,
        )
        elapsed = time.perf_counter() - t0
        trained_agns[cat] = agn_wrapper
        trained_losses[cat] = losses
        print(f"      Trained in {elapsed:.1f}s  "
              f"loss: {losses[0]:.4f} → {losses[-1]:.4f} "
              f"({(1 - losses[-1]/losses[0])*100:.0f}% reduction)")

    # ── Step 4: Cross-detection heatmap ────────────────────────────
    print(f"\n[4] Cross-detection analysis: testing each AGN on ALL pattern types...")
    print(f"\n    {'':>8s} ", end="")
    for cat in category_names:
        print(f"{cat:>12s} ", end="")
    print(f"{'Self-Gap':>12s}")
    print(f"    {'─' * 8} ", end="")
    for _ in category_names:
        print(f"{'─' * 12} ", end="")
    print(f"{'─' * 12}")

    heatmap = {}  # agn_category -> {test_category -> (gap, det_pattern, det_normal)}

    for agn_cat in category_names:
        agn = trained_agns[agn_cat]
        print(f"    AGN-{agn_cat:<3s} ", end="")
        for test_cat in category_names:
            gap, det_pos, det_norm = compute_detection_gap(agn, tok, test_cat, device)
            heatmap.setdefault(agn_cat, {})[test_cat] = (gap, det_pos, det_norm)
            print(f"{gap:+11.6f} ", end="")
        # Self-gap = gap on own trained category
        self_gap = heatmap[agn_cat][agn_cat][0]
        print(f"{self_gap:+11.6f}")

    # ── Step 5: Specialization score ───────────────────────────────
    print(f"\n[5] Specialization analysis...")
    print()
    for agn_cat in category_names:
        self_gap = heatmap[agn_cat][agn_cat][0]
        other_gaps = [heatmap[agn_cat][c][0] for c in category_names if c != agn_cat]
        mean_other = sum(other_gaps) / len(other_gaps)
        spec_ratio = self_gap / mean_other if mean_other != 0 else float('inf')

        # The contrastive objective pushes normal_detection > pattern_detection.
        # A larger gap on the trained pattern means the AGN learned to
        # differentiate its own pattern type from normal text.
        marker = "✅" if self_gap > max(other_gaps) else "⚡" if self_gap > mean_other else "——"
        print(f"    AGN-{agn_cat:<3s}  self-gap={self_gap:+.4f}  "
              f"other-gaps={[f'{g:+.4f}' for g in other_gaps]}  "
              f"mean-other={mean_other:+.4f}  ratio={spec_ratio:.2f}x  {marker}")

    # Find most specialized
    best_cat = max(category_names,
                   key=lambda c: heatmap[c][c][0] / max(
                       sum(heatmap[c][o][0] for o in category_names if o != c), 1e-8))
    print(f"\n    Most specialized: AGN-{best_cat} (largest self-vs-other ratio)")

    # ── Step 6: Generalization test — train on 6/8 pairs, test on held-out 2 ──
    print(f"\n[6] Generalization test: train on {6}/{len(PATTERN_CATEGORIES[category_names[0]]['positive'])} pairs, "
          f"test on held-out...")
    print(f"    {'Category':>8s}  {'Train Gap':>10s}  {'Test #1':>10s}  {'Test #2':>10s}  "
          f"{'Avg Test':>10s}  {'Gen Ratio':>10s}  {'Status':>8s}")
    print(f"    {'─' * 8}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 10}  {'─' * 8}")

    gen_results = {}  # category -> {train_gap, test_gaps, gen_ratio}
    gen_state_dicts = {}  # category -> state_dict (saved for syndication)

    for cat in category_names:
        data = PATTERN_CATEGORIES[cat]
        pos_texts = data["positive"]
        norm_texts = data["normal"]
        split = min(6, len(pos_texts) - 2)  # leave at least 2 for test

        # Train on first 'split' pairs
        gen_agn = AGNWrapper(model, num_patterns=4,
                             inject_at_layers=[0, 6, 12, 18, 23])
        train_agn_on_pattern(
            gen_agn, tok,
            pos_texts[:split], norm_texts[:split],
            device, num_epochs=15, lr=1e-3, verbose=False,
        )

        # Gap on first training pair (familiar)
        train_gap, _, _ = compute_detection_gap_on_texts(
            gen_agn, tok, pos_texts[0], norm_texts[0], device)

        # Gaps on held-out test pairs
        test_gaps = []
        for i in range(split, len(pos_texts)):
            tg, _, _ = compute_detection_gap_on_texts(
                gen_agn, tok, pos_texts[i], norm_texts[i], device)
            test_gaps.append(tg)

        avg_test = sum(test_gaps) / len(test_gaps) if test_gaps else 0.0
        gen_ratio = avg_test / train_gap if train_gap != 0 else float('inf')

        # Status: generalizes if test gap is in same direction and >50% of train gap
        if 0.5 < gen_ratio < 2.0 and train_gap > 0:
            status = "✅"
        elif gen_ratio > 0 and train_gap > 0:
            status = "⚡"
        else:
            status = "⚠️"

        gen_results[cat] = {
            'train_gap': train_gap,
            'test_gaps': test_gaps,
            'avg_test': avg_test,
            'gen_ratio': gen_ratio,
            'status': status,
        }

        # Save state_dict for syndication (combining later)
        gen_state_dicts[cat] = {k: v.cpu().clone() for k, v in gen_agn.agn.state_dict().items()}

        # Clean up
        test_strs = [f"{tg:+9.4f} " for tg in test_gaps]
        # Pad test columns for categories with different test sizes
        while len(test_strs) < 2:
            test_strs.append(f"{'—':>10s} ")
        print(f"    {cat:>8s}  {train_gap:+10.4f}  "
              f"{test_strs[0]}{test_strs[1]}"
              f"{avg_test:+10.4f}  {gen_ratio:+9.3f}x  {status:>8s}")

        # Clean up
        del gen_agn
        torch.cuda.empty_cache()

    # Summary
    gen_ratios = [gen_results[c]['gen_ratio'] for c in category_names
                  if gen_results[c]['gen_ratio'] != float('inf')]
    if gen_ratios:
        mean_ratio = sum(gen_ratios) / len(gen_ratios)
        print(f"\n    Mean generalization ratio: {mean_ratio:.3f}x "
              f"({'✅ generalizes' if 0.5 < mean_ratio < 2.0 else '⚡ partial' if mean_ratio > 0 else '⚠️ no generalization'})")


    # ── Step 7: Progressive syndicate — 1→2→3 AGNs, measure retention curve ──
    print(f"\n[7] Progressive syndicate: adding AGNs one at a time, measuring retention...")
    print(f"\n    Retention curve (gap on each category as AGNs are added):")
    print(f"    {'Syndicate':>12s}  ", end="")
    for cat in category_names:
        print(f"{cat:>12s}  ", end="")
    print(f"{'Mean Gap':>12s}  {'Retention':>10s}")
    print(f"    {'─' * 12}  ", end="")
    for _ in category_names:
        print(f"{'─' * 12}  ", end="")
    print(f"{'─' * 12}  {'─' * 10}")

    # Compute specialized baselines for comparison
    spec_mean_gap = sum(heatmap[cat][cat][0] for cat in category_names) / len(category_names)

    progressive_results = []  # [(level, label, gaps_dict, mean_gap, retention)]

    for level in range(1, len(category_names) + 1):
        included = category_names[:level]
        label = f"L{level}:{'+'.join(included)}"

        # Average state_dicts of included AGNs
        avg_sd = {}
        ref_cat = included[0]
        for key in gen_state_dicts[ref_cat]:
            stacked = torch.stack([gen_state_dicts[cat][key] for cat in included])
            avg_sd[key] = stacked.mean(dim=0)

        # Create AGN with averaged weights
        synd_agn = AGNWrapper(model, num_patterns=4,
                              inject_at_layers=[0, 6, 12, 18, 23])
        synd_agn.agn.load_state_dict(avg_sd)
        synd_agn._sync_agn_device()

        # Test on all categories
        gaps = {}
        for test_cat in category_names:
            gap, _, _ = compute_detection_gap(synd_agn, tok, test_cat, device)
            gaps[test_cat] = gap

        mean_gap = sum(gaps.values()) / len(gaps)
        retention = mean_gap / spec_mean_gap if abs(spec_mean_gap) > 1e-8 else float('inf')

        progressive_results.append((level, label, gaps, mean_gap, retention))

        # Print row
        print(f"    {label:>22s}  ", end="")
        for cat in category_names:
            print(f"{gaps[cat]:+11.6f}  ", end="")
        print(f"{mean_gap:+11.6f}  {retention*100:+9.0f}%")

        # Cleanup
        del synd_agn
        torch.cuda.empty_cache()

    # Retention delta per addition
    print(f"\n    Per-addition Δretention:")
    prev = 0
    for level, label, gaps, mean_gap, retention in progressive_results:
        delta = retention - prev
        if level == 1:
            print(f"    {label:>22s}  retention={retention*100:4.0f}%  (initial)")
        else:
            desc = f"Δ +{category_names[level-1]}"
            print(f"    {label:>22s}  retention={retention*100:4.0f}%  ({desc}: {delta*100:+5.0f}%)")
        prev = retention

    # Final comparison: full syndicate vs specialized per-category
    _, full_label, full_gaps, full_mean, full_ret = progressive_results[-1]
    print(f"\n    Full syndicate ({full_label}) vs Specialized per-category:")
    print(f"    {'Category':>8s}  {'Specialized':>12s}  {'Syndicate':>12s}  {'Ratio':>10s}  {'Verdict':>12s}")
    print(f"    {'─' * 8}  {'─' * 12}  {'─' * 12}  {'─' * 10}  {'─' * 12}")

    for cat in category_names:
        spec_gap = heatmap[cat][cat][0]
        synd_gap = full_gaps[cat]
        ratio = synd_gap / spec_gap if spec_gap != 0 else float('inf')

        if ratio > 0.5:
            verdict = "✓ retains"
        elif ratio > 0:
            verdict = "⚡ partial"
        else:
            verdict = "⚠️ lost"
        print(f"    {cat:>8s}  {spec_gap:+11.4f}  {synd_gap:+11.4f}  {ratio:+9.3f}x  {verdict:>12s}")

    print(f"\n    Full syndicate retention: {full_ret:.1%} of specialized mean self-gap")

    if full_ret > 0.5:
        print(f"    ✅ Progressive syndicate converges to GENERALIST (retains {full_ret:.0f}%)")
    else:
        print(f"    ⚠️  Progressive syndicate results in DILUTION (only {full_ret:.0f}% retained)")

    # ── Weighted syndicate — weight each AGN by specialization ratio ──
    print(f"\n    ── Weighted syndicate (by specialization ratio) vs Uniform ──")

    # Compute specialization weights from heatmap
    spec_weights = {}
    for cat in category_names:
        self_gap = heatmap[cat][cat][0]
        other_mean = sum(heatmap[cat][o][0] for o in category_names if o != cat) / (len(category_names) - 1)
        spec_weights[cat] = self_gap / other_mean if other_mean != 0 else 1.0
    weight_sum = sum(spec_weights.values())
    # Normalize to sum=1
    for cat in category_names:
        spec_weights[cat] /= weight_sum

    print(f"    Spec weights: ", end="")
    for cat in category_names:
        print(f"{cat}={spec_weights[cat]:.3f}  ", end="")
    print()

    # Weighted progressive syndicate (same order: MCQ, MATH, CODE)
    print(f"\n    Weighted retention curve:")
    print(f"    {'Syndicate':>22s}  ", end="")
    for cat in category_names:
        print(f"{cat:>12s}  ", end="")
    print(f"{'Mean Gap':>12s}  {'Ret':>10s}  {'vs Unif':>10s}")
    print(f"    {'─' * 22}  ", end="")
    for _ in category_names:
        print(f"{'─' * 12}  ", end="")
    print(f"{'─' * 12}  {'─' * 10}  {'─' * 10}")

    weighted_results = []

    for level in range(1, len(category_names) + 1):
        included = category_names[:level]
        label = f"L{level}:w{'+'.join(included)}"

        # Weighted average: normalize included weights
        inc_weights = {cat: spec_weights[cat] for cat in included}
        inc_sum = sum(inc_weights.values())
        for cat in included:
            inc_weights[cat] /= inc_sum

        # Weighted average of state_dicts
        avg_sd = {}
        ref_cat = included[0]
        for key in gen_state_dicts[ref_cat]:
            weighted_sum = torch.zeros_like(gen_state_dicts[ref_cat][key])
            for cat in included:
                weighted_sum += gen_state_dicts[cat][key] * inc_weights[cat]
            avg_sd[key] = weighted_sum

        # Create AGN
        synd_agn = AGNWrapper(model, num_patterns=4,
                              inject_at_layers=[0, 6, 12, 18, 23])
        synd_agn.agn.load_state_dict(avg_sd)
        synd_agn._sync_agn_device()

        # Test
        gaps = {}
        for test_cat in category_names:
            gap, _, _ = compute_detection_gap(synd_agn, tok, test_cat, device)
            gaps[test_cat] = gap

        mean_gap = sum(gaps.values()) / len(gaps)
        retention_w = mean_gap / spec_mean_gap if abs(spec_mean_gap) > 1e-8 else float('inf')

        # Get uniform retention for comparison
        _, _, _, _, uniform_ret = progressive_results[level - 1]
        vs_unif = retention_w - uniform_ret

        weighted_results.append((level, label, gaps, mean_gap, retention_w, vs_unif))

        # Save final (L3) weighted state_dict for Model B transfer
        if level == len(category_names):
            weighted_full_sd = {k: v.clone() for k, v in avg_sd.items()}

        print(f"    {label:>22s}  ", end="")
        for cat in category_names:
            print(f"{gaps[cat]:+11.6f}  ", end="")
        print(f"{mean_gap:+11.6f}  {retention_w*100:+9.0f}%  {vs_unif*100:+9.1f}%")

        del synd_agn
        torch.cuda.empty_cache()

    # Weighted vs Uniform comparison summary
    print(f"\n    Weighted vs Uniform comparison:")
    print(f"    {'Syndicate':>22s}  {'Uniform Ret':>12s}  {'Weighted Ret':>12s}  {'Delta':>10s}")
    print(f"    {'─' * 22}  {'─' * 12}  {'─' * 12}  {'─' * 10}")
    for i, (level, label, _, _, ret_w, vs_u) in enumerate(weighted_results):
        _, u_label, _, _, ret_u = progressive_results[i]
        print(f"    {label:>22s}  {ret_u*100:+11.0f}%  {ret_w*100:+11.0f}%  {vs_u*100:+9.1f}%")

    # Final verdict
    _, w_full_label, _, _, w_full_ret, _ = weighted_results[-1]
    _, u_full_label, _, _, u_full_ret = progressive_results[-1]
    winner = "WEIGHTED" if w_full_ret > u_full_ret else "UNIFORM" if u_full_ret > w_full_ret else "TIE"
    print(f"\n    Final: Uniform={u_full_ret:.1%}  Weighted={w_full_ret:.1%}  →  {winner} wins")

    # Save weighted syndicate for Model B transfer
    weighted_agn = AGNWrapper(model, num_patterns=4,
                              inject_at_layers=[0, 6, 12, 18, 23])
    weighted_agn.agn.load_state_dict(weighted_full_sd)
    weighted_agn._sync_agn_device()
    save_agn(weighted_agn, "/tmp/agn_weighted.pt")
    print(f"    Weighted AGN saved to /tmp/agn_weighted.pt")


    # ── Step 8: Generate samples with each AGN ─────────────────────
    print(f"\n[8] Generation samples (each AGN on its own test prompt)...")
    config = SuppressionConfig(strength=0.5, detection_threshold=0.3, integration_weight=0.5)

    for cat in category_names:
        prompt = PATTERN_CATEGORIES[cat]["test_prompt"]
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)

        # With trained AGN
        with torch.no_grad():
            out = trained_agns[cat].generate_with_agn(
                ids, max_new_tokens=20, temperature=0.7, suppression_config=config)
            text_agn = tok.decode(out[0], skip_special_tokens=True)

        # Baseline (no AGN)
        with torch.no_grad():
            out_bl = model.generate(
                ids, max_new_tokens=20, temperature=0.7, do_sample=True,
                pad_token_id=tok.pad_token_id or tok.eos_token_id)
            text_bl = tok.decode(out_bl[0], skip_special_tokens=True)

        new_agn = text_agn[len(prompt):].strip()[:60]
        new_bl = text_bl[len(prompt):].strip()[:60]
        print(f"\n    [{cat}] AGN:   \"…{new_agn}\"")
        print(f"    [{cat}] No AGN: \"…{new_bl}\"")

    # ── Step 9: Save best AGN + transfer to Model B ───────────────
    print(f"\n[9] Saving best AGN ({best_cat}) and transferring to fresh Model B...")
    save_path = "/tmp/agn_best_pattern.pt"
    save_agn(trained_agns[best_cat], save_path)

    t0 = time.perf_counter()
    model_b, _, _ = load_agn_model(
        "openbmb/MiniCPM5-1B", num_patterns=4,
        inject_at_layers=[0, 6, 12, 18, 23],
    )
    agn_b = load_agn(save_path, model_b, suppression_strength=1.0)
    print(f"    Model B loaded in {time.perf_counter() - t0:.1f}s")

    # Verify transfer
    print(f"\n[10] Verify transfer to Model B — 3-way comparison...")

    # Load all 3 AGNs onto Model B
    # 1. Best specialized (already loaded as agn_b)
    # 2. Uniform syndicate (build fresh from gen_state_dicts)
    unif_sd = {}
    ref_cat = category_names[0]
    for key in gen_state_dicts[ref_cat]:
        stacked = torch.stack([gen_state_dicts[cat][key] for cat in category_names])
        unif_sd[key] = stacked.mean(dim=0)
    agn_unif = AGNWrapper(model_b, num_patterns=4, inject_at_layers=[0, 6, 12, 18, 23])
    agn_unif.agn.load_state_dict(unif_sd)
    agn_unif._sync_agn_device()

    # 3. Weighted syndicate (load from saved file)
    agn_weighted = load_agn("/tmp/agn_weighted.pt", model_b, suppression_strength=1.0)

    print(f"\n    3-way detection gap comparison on Model B:")
    print(f"    {'Category':>8s}  {'Specialized':>12s}  {'Uniform':>12s}  {'Weighted':>12s}  {'Best':>12s}")
    print(f"    {'─' * 8}  {'─' * 12}  {'─' * 12}  {'─' * 12}  {'─' * 12}")

    best_scores = {"specialized": 0, "uniform": 0, "weighted": 0}
    for test_cat in category_names:
        gap_spec, _, _ = compute_detection_gap(agn_b, tok, test_cat, device)
        gap_unif, _, _ = compute_detection_gap(agn_unif, tok, test_cat, device)
        gap_w, _, _ = compute_detection_gap(agn_weighted, tok, test_cat, device)

        best = max(gap_spec, gap_unif, gap_w)
        if gap_spec == best: best_scores["specialized"] += 1
        if gap_unif == best: best_scores["uniform"] += 1
        if gap_w == best: best_scores["weighted"] += 1
        best_mark = "SPEC" if gap_spec == best else "UNIF" if gap_unif == best else "WGTD"

        print(f"    {test_cat:>8s}  {gap_spec:+11.4f}  {gap_unif:+11.4f}  {gap_w:+11.4f}  {best_mark:>12s}")

    # Summary
    mean_spec = sum(compute_detection_gap(agn_b, tok, c, device)[0] for c in category_names) / len(category_names)
    mean_unif = sum(compute_detection_gap(agn_unif, tok, c, device)[0] for c in category_names) / len(category_names)
    mean_w = sum(compute_detection_gap(agn_weighted, tok, c, device)[0] for c in category_names) / len(category_names)

    print(f"    {'Mean':>8s}  {mean_spec:+11.4f}  {mean_unif:+11.4f}  {mean_w:+11.4f}")
    print(f"\n    Category wins: specialized={best_scores['specialized']}, "
          f"uniform={best_scores['uniform']}, weighted={best_scores['weighted']}")

    # State dict verification for specialized AGN
    sd_a = trained_agns[best_cat].agn.state_dict()
    sd_b = agn_b.agn.state_dict()
    all_match = all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
    match_str = "✅ All AGN params matched" if all_match else "⚠️  Some params differ"
    print(f"    {match_str} — cellular memory transferred intact")

    # Cleanup
    del agn_unif, agn_weighted
    torch.cuda.empty_cache()

    # ── Step 11: Summary table ────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("SPECIALIZATION SUMMARY")
    print(f"{'=' * 72}")
    print(f"    {'AGN trained on':<16s} ", end="")
    for cat in category_names:
        print(f"{'tested on ' + cat:<16s}", end="")
    print(f"{'self/other':>12s}")
    print(f"    {'─' * 16} ", end="")
    for _ in category_names:
        print(f"{'─' * 16}", end="")
    print(f"{'─' * 12}")

    for agn_cat in category_names:
        print(f"    {agn_cat:<16s} ", end="")
        gaps = [heatmap[agn_cat][c][0] for c in category_names]
        for g in gaps:
            print(f"{g:+15.4f} ", end="")
        other_mean = sum(g for i, g in enumerate(gaps)
                         if category_names[i] != agn_cat) / (len(category_names) - 1)
        self_idx = category_names.index(agn_cat)
        print(f"{gaps[self_idx] / other_mean:+.2f}x" if other_mean else "  ∞")

    print(f"\n    Best AGN ({best_cat}) saved to {save_path} and verified on Model B.")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
