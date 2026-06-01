# Contributing to AGN for MiniCPM5-1B

Thanks for your interest! This project is in active research-stage development. All contributions — issues, PRs, experiments, documentation — are welcome.

## Getting Started

```bash
git clone https://github.com/KidIkaros/agn-minicpm
cd agn-minicpm
python3 -m venv .venv
source .venv/bin/activate
make install
```

### Common tasks

```bash
make test          # run all tests
make lint          # ruff check
make typecheck     # pyright (informational)
make test-coverage # test with coverage report
make clean         # remove build artifacts
```

## Development Workflow

1. **Find or open an issue** — tell everyone what you're working on.
2. **Fork and branch** — use a descriptive name like `fix/pattern-collapse` or `feat/new-detector`.
3. **Make changes** — keep them focused on a single concern.
4. **Test locally** — run the test suite and make sure existing tests pass.
5. **Open a PR** — link the issue and describe what changed and why.

## Code Guidelines

### Style

- Follow the existing style in the file you're editing.
- Line length is not strictly enforced (E501 ignored in CI).
- Use descriptive variable names — this is a research codebase; clarity matters more than brevity.
- Add docstrings to public functions and classes following the existing NumPy-style convention.

### Imports

- Within the `agn_minicpm` package, **always use relative imports**:
  ```python
  # Good
  from .hcr_neuron import HCRNeuron
  from .glial_layer import AGNWrapper

  # Bad
  from agn_minicpm.hcr_neuron import HCRNeuron
  from hcr_neuron import HCRNeuron
  ```
- Experiment scripts at the project root may import from installed packages or use `sys.path` — but prefer importing from the installed package:
  ```python
  # Preferred
  from agn_minicpm import load_agn_model, AGNWrapper
  ```

### Device & Dtype

- Always sync device/dtype to the incoming tensor. See any `forward()` method for the pattern:
  ```python
  target_dtype = hidden_states.dtype
  target_device = hidden_states.device
  if not hasattr(self, '_current_dtype') or self._current_dtype != target_dtype:
      self._current_dtype = target_dtype
      self.some_module = self.some_module.to(device=target_device, dtype=target_dtype)
  ```
- This is essential for mixed-precision training and AMD ROCm compatibility.

### Tensors over Python floats

- Keep operations differentiable. Use tensor operations instead of `.item()` where possible:
  ```python
  # Good
  loss = detection.mean() * weight

  # Avoid unless necessary for control flow
  threshold = detection.mean().item()
  ```

## Testing

- **Every PR must pass the test suite.** Run:
  ```bash
  pytest tests/ -q --tb=short
  ```
- If you add a new component, add tests in the appropriate `tests/test_*.py` file.
- New tests should cover normal operation, edge cases, and failure modes.
- Use `pytest` fixtures and parametrize where appropriate.

## Pull Request Process

1. Ensure all tests pass.
2. Update documentation (README, docstrings) if your change affects the public API.
3. If you add a dependency, update `pyproject.toml` and explain why it's needed.
4. If you modify an exported symbol (function, class, constant), update all references.
5. Keep PRs small — one feature or fix per PR.

## CI

The repository runs automated tests on push/PR to `main` via GitHub Actions:

- **Python 3.10 and 3.11** matrix
- **Ruff** linting (informational — won't block)
- **Pyright** typechecking (informational — won't block)
- **Pytest** — all tests must pass

## Questions?

Open a [GitHub Discussion](https://github.com/KidIkaros/agn-minicpm/discussions) or an issue.
