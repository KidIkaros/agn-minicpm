# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it privately.

**Do not open a public issue.** Instead, send a description to the project maintainers via GitHub's private vulnerability reporting, or open a [security advisory](https://github.com/KidIkaros/agn-minicpm/security/advisories/new).

We will acknowledge receipt within 48 hours and work on a fix before public disclosure.

## Scope

This project is research-stage software for artificial glial networks. Security issues may include:

- Unsafe deserialization of model checkpoints (`.pt`, `.pth` files)
- Remote code execution via malicious model weights
- Data leakage through generated content
- Denial of service via crafted inputs during generation or training

## Safe Usage

- **Only load checkpoints you trust.** The `torch.load()` function used for
  model checkpoints can execute arbitrary code. Always load `.pt` files from
  trusted sources.
- **Run in isolated environments** when processing untrusted data.
- **Use virtual environments** (venv) rather than system Python to limit
  blast radius.

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
