# Symbiotic AGN: Co-Adaptive Design

## What our experiments revealed

The cross-architecture transfer failure (Phase 3) was not a bug — it was a signal. The AGN *correctly* learned patterns in MiniCPM's hidden state space. When we forced those same weights onto Qwen, they failed because **the AGN had specialized to MiniCPM's specific architecture**. This is exactly what symbiosis predicts: a specialist that adapts to its host cannot be transplanted.

But notice what *did* work:

| Capability | Result | What it tells us |
|---|---|---|
| Within-arch detection | +0.208 gap, 100% positive | AGN can learn quality patterns |
| Viewport projection | CosSim ~0 across arches | Each arch's viewport space is unique |
| Pattern vector transfer | 20/125 params matched | Shape-based compatibility ≠ functional transfer |
| L12 best transfer | +0.050x (vs −0.084x at L0) | Middle layers have *some* abstract structure |

## The two competing framings

### Framing A: Transplant (what we tried)
```
Train AGN on Model A → Freeze → Load onto Model B → Expect it to work
```
This treats the AGN like an organ transplant. It assumes pattern vectors encode universal quality features that work regardless of the underlying model. **Our data disproves this.** The viewport-projected hidden states are orthogonal between architectures (CosSim ≈ 0), so the pattern vectors receive completely different inputs on Model B than they trained on with Model A.

### Framing B: Symbiosis (what you're proposing)
```
Model A + AGN_A → co-adapt over time
Model B + AGN_B → co-adapt over time (same AGN architecture, different specialization)

Occasional knowledge exchange:
AGN_A sends behavioral summaries → AGN_B incorporates as prior
```
This treats each AGN as an *individual* that adapts to its host model, while still being able to communicate behavioral insights with other AGN instances. **This is what glial cells actually do in biology** — each astrocyte adapts to its local neural environment while participating in a global calcium signaling network.

## The symbiotic AGN architecture

### Core principle: Two timescales of adaptation

```
Fast timescale (per-generation):
  Model generates tokens → AGN detects patterns → AGN applies steering
  ↑                                                    |
  └────────────── Feed back into next token ───────────┘

Slow timescale (per-adaptation phase):
  AGN observes model behavior over many generations
  → Updates pattern vectors to match model's hidden state distribution
  → Refines suppression thresholds based on observed outcomes
  → Sends compressed "experience" to other AGN instances
```

### What changes from the current design

| Component | Current (Static) | Symbiotic (Adaptive) |
|---|---|---|
| **Pattern vectors** | Fixed after training | Continuously updated via Hebbian-like learning |
| **viewport_in** | Random init, frozen on target | Adapted to each model's hidden state distribution |
| **Detection threshold** | Learned on source data | Self-calibrating based on model's output distribution |
| **Suppression strength** | Fixed hyperparameter | Adjusted based on observed correction efficacy |
| **Knowledge transfer** | Weight copying (fails) | Behavioral distillation (compressed summaries) |

### How cross-architecture knowledge transfer would work

Instead of copying weights, we transfer *behavioral profiles*:

```
Source AGN (trained on Model A):
  - "I detect pattern X at layer 12 when the model produces step-by-step reasoning"
  - "My detection threshold for pattern X is 0.35"
  - "Suppressing pattern X improves correctness by 12%"

Target AGN (adapting to Model B):
  - Receives this as a *prior*, not as frozen weights
  - "I should look for something like pattern X at a functionally similar layer"
  - "Start with threshold ≈ 0.35, then adjust as I observe Model B's behavior"
  - "Apply suppression cautiously until I verify it helps Model B"
```

This is analogous to how human knowledge transfer works: you don't get someone else's neural connections copied into your brain; you get a compressed description of their experience that you then adapt to your own cognitive architecture.

### The experiment that would test this

**Phase A: Symbiotic co-adaptation**
1. Attach a fresh AGN to MiniCPM
2. Generate 100+ samples with the model, letting the AGN observe hidden states
3. The AGN's pattern vectors adapt online to MiniCPM's hidden state distribution
4. Measure: does the AGN learn meaningful quality patterns faster than random init?

**Phase B: Cross-instance knowledge transfer**
1. Train AGN_A on MiniCPM until it converges
2. Extract a "behavioral summary" (compressed statistics of pattern vectors, thresholds, which layers matter)
3. Initialize AGN_B on Qwen using this summary as a prior
4. Compare: does AGN_B converge faster with the prior than from scratch?

**Phase C: Continuous co-adaptation**
1. Let AGN + Model generate in a loop
2. AGN observes outputs, updates patterns, applies corrections
3. Model generates differently under correction
4. AGN observes new outputs, adjusts further
5. Does this loop converge to a stable symbiotic state?

### The deeper implication

If symbiosis is the right model, then the current viewport design has a fundamental flaw: **viewport_in should not be initialized randomly on the target architecture.** It should be *adapted* to the target model's hidden state distribution before the pattern vectors are expected to work.

This suggests a two-phase training protocol:

```
Phase 1: Adapter training (viewport_in only)
  - Freeze pattern vectors (random)
  - Train viewport_in to maximize mutual information between
    hidden_dim input and viewport_dim output
  - Essentially learn a "dictionary" that maps model-specific
    hidden states into a canonical representation space

Phase 2: Joint adaptation (full AGN)
  - Unfreeze all parameters
  - Train pattern vectors + suppression + gate
  - viewport_in continues to adapt, maintaining the alignment
    learned in Phase 1
```

This would make the AGN truly symbiotic: it first learns to "read" the model's internal language, then learns to "speak back" to it through corrections.

## The philosophical point

The transplant framing failed because it treats intelligence as *extractable and transferable*. The symbiosis framing succeeds because it treats intelligence as *emergent from relationship*.

A BERT + adapted AGN is not "BERT with Claude's patterns copied in." It's "BERT with a companion network that learned to understand BERT specifically, and brings its own quality intuitions to the partnership."

This is closer to the biological metaphor than anything we've built so far. Real glial cells don't work the same way in every brain — they adapt to their local neural environment, forming unique relationships with the neurons they support. The knowledge that matters isn't the weights; it's the *adaptive capacity* to form these relationships quickly.
