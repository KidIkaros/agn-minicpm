# Cross-Architecture AGN Transfer — Experiment Design

## Hypothesis

> **An AGN trained to detect "good behavior" on one model can transfer that detection ability to a different model (different architecture, different hidden_dim), and can steer that model's outputs toward better quality.**

This is the critical test of whether the AGN learns *model-independent* behavioral patterns or *model-specific* activation fingerprints.

---

## The Core Challenge

| | Source (MiniCPM5-1B) | Target (Qwen3.5-4B) |
|---|---|---|
| hidden_dim | 1920 | 2560 |
| layers | 24 | 32 |
| vocab_size | ~73k | 248,320 |
| arch | LLaMA-like | Linear attn + MTP |

The hidden_dim mismatch means **we cannot directly transfer state_dicts**. This is actually good — it forces us to solve the architecture-agnostic problem.

---

## Experiment Phases

### Phase 0: Infrastructure — Build the "Viewport" Adapter

The core insight: we don't need identical hidden_dims. We need a **fixed-size canonical space** that any model's activations can project into.

```
┌─────────────────────┐     ┌────────────┐     ┌─────────────────────┐
│ MiniCPM hidden (1920)│ ──→ │ Viewport   │ ──→ │ Canonical AGN space │
└─────────────────────┘     │ Adapter    │     │      (1024-dim)      │
                            │ (Linear)   │     └─────────────────────┘
┌─────────────────────┐     └────────────┘          ↕ (shared)
│ Qwen hidden (2560)  │ ──→ │ Viewport   │ ──→ │ Canonical AGN space │
└─────────────────────┘     │ Adapter    │     │      (1024-dim)      │
                            │ (Linear)   │     └─────────────────────┘
                            └────────────┘
```

**What changes in the codebase:**
- `FusedPatternDetector` gets a new `viewport_dim` parameter (default 1024)
- Before cosine similarity, hidden states pass through a learned linear projection: `hidden_dim → viewport_dim`
- Pattern vectors live in `viewport_dim`, not `hidden_dim`
- Each model gets its own viewport adapter (tiny: 1 linear layer per injection layer)

**Implied change to AGN architecture:**
- AGN pattern vectors become architecture-agnostic (live in viewport space)
- The viewport adapter is the only model-specific part
- Syndication (averaging) works across AGNs from different models because they share the viewport dimension

---

### Phase 1: Data Generation — "Good" vs "Flawed" Outputs

Generate paired outputs from MiniCPM where we control quality:

| Quality | Method | Expected Pattern |
|---|---|---|
| **"Good"** | High temperature (0.9), top_p=0.95, diverse prompts | Well-structured, varied, coherent |
| **"Flawed"** | Low temperature (0.1), greedy decoding, repetitive prompts | Repetitive, short, generic |
| **"Confused"** | Add noise to logits (σ=0.5), high temperature | Incoherent, erratic |

For each prompt in a test suite of ~20 prompts, generate both versions and extract:
1. **Last hidden state** from each injection layer (for viewport adapter training)
2. **Generated token sequence** (for behavioral pattern analysis)
3. **Logits at each step** (for output-level pattern detection)

**Prompt categories** (reuse from demo_train_transfer.py):
- MCQ reasoning questions
- Math step-by-step problems
- Code generation tasks
- Open-ended Q&A (free text)

**Output:** Dataset of `(prompt, good_hidden_states, flawed_hidden_states, tokens)` pairs.

---

### Phase 2: AGN Training — Detect "Good" vs "Flawed"

Train an AGN (with viewport adapter) on MiniCPM hidden states to distinguish good from flawed outputs.

**Architecture:**
```
Hidden state (1920) → Viewport Linear (→1024) → FusedPatternDetector (canonical)
                                                       ↓
                                                Pattern vector 1: "high quality"
                                                Pattern vector 2: "confused/repetitive"
                                                Pattern vector 3: "well-structured"
```

**Loss:** Contrastive (same as demo_train_transfer.py):
```
loss = relu(margin + detection(flawed) - detection(good))
```

**Expected result:** AGN learns to produce higher detection on "good" outputs — establishing that it can distinguish output quality.

**Metrics:**
- Detection gap (good − flawed): should be positive
- Specialization ratio: does pattern 1 ("high quality") dominate?
- Confusion matrix: how well does it separate the 3 quality levels?

---

### Phase 3: Cross-Architecture Transfer to Qwen

Load Qwen3.5-4B, create viewport adapter (2560 → 1024), attach the trained AGN.

**Critical test:** Does the AGN detect "good" vs "flawed" on Qwen's hidden states **without retraining**?

| Sub-experiment | What we test | Expected if hypothesis holds |
|---|---|---|
| **3a: Zero-shot** | Load AGN as-is on Qwen with Qwen viewport (random init) | Detection gaps shrink but remain positive — pattern structure survives |
| **3b: Viewport-only training** | Train only Qwen's viewport adapter (AGN frozen) | Detection gaps recover to near MiniCPM levels |
| **3c: Full fine-tune** | Train viewport + AGN together on Qwen | Detection gaps match or exceed MiniCPM |

**Key metric:** Cross-model generalization ratio:
```
gen_ratio = detection_gap_on_Qwen / detection_gap_on_MiniCPM
```

If gen_ratio > 0.5 (even in 3a), the AGN has learned model-independent behavioral patterns.

---

### Phase 4: Syndication Test (if Phase 3 succeeds)

Train AGNs on multiple "strong" models (simulated), syndicate them, and test on a "weak" model.

```
AGN-Qwen + AGN-MiniCPM-good
         ↓
    Average state_dicts
         ↓
    Syndicated AGN
         ↓
    Load onto small BERT-like model
         ↓
    Does it detect quality?
```

This directly tests the user's vision: syndicated frontier AGN transferred to a smaller model.

---

### Phase 5: Steering (if Phases 3-4 succeed)

The final step: use AGN detection to **steer** the weaker model's outputs.

**Method:** Instead of suppressing hidden states (current approach), apply a **logit bias**:
```
logits = logits + AGN_correction_vector * scale
```

Where `AGN_correction_vector` is derived from the suppression signal (which lives in viewport space, projected back through the viewport adapter).

**Control experiment:** Does logit steering improve output quality as measured by:
- Human evaluation (preferred outputs)
- Perplexity (more natural = lower perplexity)
- Task success rate (e.g., does the model answer correctly?)

---

## Measurement Framework

| Metric | What it tells us | Target |
|---|---|---|
| Detection gap (good − flawed) | AGN can distinguish quality | > 0.05 |
| Gen ratio (Qwen / MiniCPM) | Cross-model transfer works | > 0.5 |
| Syndication retention | Averaging preserves quality | > 70% |
| Steering improvement | AGN actually helps | Measurable Δ in output quality |

---

## Relationship to Existing Experiments

This builds on our demo_train_transfer.py findings:

| Finding | Used here |
|---|---|
| Pattern specialization (1.44× to 1.92×) | We train patterns for "high quality" vs "flawed" |
| Generalization (0.95× on held-out) | Supports cross-model transfer hypothesis |
| Syndication retention (86%) | Supports multi-model AGN averaging |
| Cross-model transfer (identical state_dict) | Extending to cross-ARCHITECTURE transfer |

---

## Success Criteria

1. **Phase 3a success**: gen_ratio > 0.3 on zero-shot (quality detection survives architecture change)
2. **Phase 3b success**: gen_ratio > 0.7 after viewport-only training (pattern vectors are architecture-agnostic)
3. **Phase 4 success**: syndicated AGN retains >60% on a third model
4. **Phase 5 success**: steering measurably improves output quality (verified by human eval or automated metrics)

If ALL phases succeed, we've shown that the AGN learns **model-independent behavioral representations** — supporting the vision of a portable "good behavior" module trained on frontier models and deployed on weaker ones.
