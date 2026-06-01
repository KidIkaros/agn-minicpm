# AGN for MiniCPM5-1B

**Artificial Glial Network** — a biology-inspired secondary network that monitors, modulates, and suppresses over-learned behavioral patterns in LLMs.

> Based on HCR (Hierarchical Correlation Reconstruction) neurons — [arXiv:2405.05097](https://arxiv.org/abs/2405.05097)

## Overview

Large language models like MiniCPM5-1B can develop unwanted behavioral patterns from training data — e.g., MCQ-style formatting ("Answer: A) ... B) ...") in contexts where it doesn't belong. The AGN acts as a **secondary neural network** that:

1. **Monitors** hidden states for pattern signatures (Microglia / pattern detector)
2. **Allocates compute** based on task difficulty (Astrocyte / resource allocator)
3. **Suppresses** unwanted activations by routing through appropriate pathways (Oligodendrocyte / gate controller)

## Installation

### Recommended: use a virtual environment

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the package in editable mode
pip install -e .

# Or with dev/test dependencies
pip install -e ".[dev]"
```

### System Python (PEP 668)

Modern Linux distributions protect the system Python with [PEP 668](https://peps.python.org/pep-0668/). If you see:

```
error: externally-managed-environment
```

You have three options:

1. **Use a virtual environment (recommended)** — see above.
2. **Use `--break-system-packages`** — only if you understand the risks:
   ```bash
   pip install -e . --break-system-packages
   ```
3. **Install with your project's venv** — if you already have one (e.g., `~/.venv/rocm`):
   ```bash
   /path/to/venv/bin/python -m pip install -e .
   ```

## Quick Start

```python
from agn_minicpm import load_agn_model

# Load MiniCPM5-1B with AGN wrapper
model, agn, tokenizer = load_agn_model(
    "openbmb/MiniCPM5-1B",
    num_patterns=4,
    suppression_strength=1.0,
    inject_at_layers=[0, 6, 12, 18, 23],
)

# Generate with AGN suppression
input_ids = tokenizer("What is 15 + 27?", return_tensors="pt").input_ids
output = agn.generate_with_agn(input_ids, max_new_tokens=50)
print(tokenizer.decode(output[0]))
```

## CLI Usage

After installing, use the `agn` command:

```bash
# Visualize pattern vectors
agn viz

# View GPU info
agn info

# Run benchmark
agn benchmark

# Train AGN
agn train
```

## Architecture

### Components

| Component | Biological Analogy | Function |
|-----------|-------------------|----------|
| `MicrogliaDetector` | Microglia (immune cells) | Monitors hidden states for unwanted pattern signatures |
| `AstrocyteResourceAllocator` | Astrocytes (metabolic support) | Routes compute based on task difficulty, skips layers when confident |
| `OligodendrocyteGateController` | Oligodendrocytes (myelin) | Controls information pathways, applies suppression vectors |

### How It Works

1. **Forward pass** through the base model captures hidden states at injection layers
2. **Pattern detection** computes match scores against learned pattern signatures
3. **Suppression signals** are generated based on detection strength
4. **Gating** blends original and suppressed activations through pathway routing
5. **Output** uses the base model's LM head for token generation — AGN never produces tokens itself

### HCR Framework

All components are built on HCR (Hierarchical Correlation Reconstruction) neurons:
- **Joint distribution layers**: propagate both mean and variance (uncertainty-aware)
- **Bidirectional cells**: allow forward/backward information flow
- **Local learning**: pattern vectors adapt via Hebbian updates (no backprop needed)

## Package Structure

```
agn-minicpm/
├── agn_minicpm/                 # Main package
│   ├── __init__.py              # Public API, loaders, savers
│   ├── cli.py                   # CLI entry point (agn command)
│   ├── hcr_neuron.py            # HCR neuron implementation
│   ├── glial_layer.py           # AGN wrapper + SuppressionConfig
│   ├── glial_layer_fused.py     # Fused (12.5x faster) implementation
│   ├── pattern_detector.py      # Microglia pattern detection
│   ├── resource_allocator.py    # Astrocyte compute routing
│   ├── gate_controller.py       # Oligodendrocyte pathway gating
│   ├── hcr_rl.py                # HCR reinforcement learning
│   └── visualize_patterns.py    # PCA/t-SNE visualization
├── scripts/                     # Experiment & profiling scripts
│   ├── train_compare.py         # Training comparison with/without AGN
│   ├── benchmark_agn.py         # AGN performance benchmarks
│   ├── profile_generate.py      # Generation profiling
│   ├── sweep_repulsion_strength.py
│   ├── sweep_viewport_dim.py
│   └── ... (14 experiment scripts)
├── tests/                       # Test suite (465+ tests)
├── pyproject.toml               # Modern Python packaging
└── README.md
```

## Training

### Suppression-Enhanced Training

```python
from agn_minicpm import AGNWrapper, SuppressionConfig

agn = AGNWrapper(base_model, num_patterns=4, inject_at_layers=[0, 6, 12, 18, 23])

config = SuppressionConfig(
    strength=0.8,
    detection_threshold=0.2,
    integration_weight=0.5,
    use_contrastive_loss=True,
)

loss = agn.train_step(
    input_ids_mcq,
    labels=labels,
    suppression_config=config,
    normal_input_ids=input_ids_normal,
)
loss.backward()
```

### Hebbian Adaptation (Online Learning)

```python
# Observation phase: adapt pattern vectors to model's hidden state distribution
agn.enable_online_learning(lr=0.01, repulsion_strength=0.3)
for _ in range(100):
    agn.hebbian_adapt_step(input_ids, lr=0.01)
agn.disable_online_learning()

# Now enable suppression for steering
output = agn.generate_with_agn(input_ids, suppression_config=config)
```

### Contrastive Learning

Uses paired MCQ/normal inputs to explicitly push normal detection above MCQ detection:

```python
loss = agn.train_step_contrastive(
    input_ids_mcq,
    input_ids_normal,
    labels=labels,
    suppression_config=SuppressionConfig(use_contrastive_loss=True),
)
```

## Cross-Architecture Transfer

Pattern vectors live in a canonical **viewport space** (default: 1024-d). This enables transferring trained AGN across different model architectures:

```python
from agn_minicpm import save_agn, load_agn

# Save from source model
save_agn(agn_wrapper, "/tmp/agn_weights.pt")

# Load onto a different model (viewport adapters initialize fresh)
model2 = AutoModelForCausalLM.from_pretrained("other/model")
agn2 = load_agn("/tmp/agn_weights.pt", model2)
```

## Visualization

```bash
# Generate PCA + t-SNE visualization of pattern vectors
python -m agn_minicpm.visualize_patterns
# Opens /tmp/pattern_visualization.html

# Or via CLI
agn viz
```

The visualization shows:
- 2D PCA and t-SNE projections of all 80 pattern vectors (4 conditions × 5 layers × 4 patterns)
- Cosine similarity heatmaps per condition and per layer
- Tooltips with condition, layer, and pattern info on hover
- Filter/search to highlight specific layers, conditions, or patterns

## Configuration

### `SuppressionConfig`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strength` | 0.5 | Overall suppression strength (0–1) |
| `detection_threshold` | 0.3 | Minimum detection to trigger suppression (0–1) |
| `integration_weight` | 0.5 | How much suppression affects output (0–1) |
| `use_contrastive_loss` | False | Use contrastive loss for MCQ-specific suppression |
| `contrastive_margin` | 0.15 | Minimum separation between normal and MCQ detection |
| `contrastive_alpha` | 0.03 | Weight for additional MCQ detection penalty |

## Tests

```bash
# Run all tests
pytest tests/ -q

# Run with coverage
pytest tests/ --cov=agn_minicpm -q

# Run specific test file
pytest tests/test_components.py -q
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on development workflow, code style, testing, and PR process.

## License

MIT

## Citation

If you use this work, please cite the HCR paper:

```bibtex
@article{hcr2024,
  title={Hierarchical Correlation Reconstruction: A Framework for Local Learning Beyond Backpropagation},
  author={...},
  journal={arXiv:2405.05097},
  year={2024}
}
```
