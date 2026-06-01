.PHONY: test lint typecheck clean install

# ── Tests ──────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-quick:
	pytest tests/ -q --tb=line

test-coverage:
	pytest tests/ --cov=agn_minicpm --cov-report=term-missing -q

# ── Lint ───────────────────────────────────────────────────────────
lint:
	ruff check agn_minicpm/ --ignore=E501,F403,F405

lint-fix:
	ruff check agn_minicpm/ --ignore=E501,F403,F405 --fix

# ── Typecheck ──────────────────────────────────────────────────────
typecheck:
	pyright agn_minicpm/ --level warning 2>&1 || true

# ── Package ────────────────────────────────────────────────────────
install:
	pip install -e ".[dev]"

build:
	python -m build

clean:
	rm -rf build/ dist/ *.egg-info/ __pycache__/
	find . -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete

# ── All ────────────────────────────────────────────────────────────
all: lint typecheck test
