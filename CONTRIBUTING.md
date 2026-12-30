# Contributing to CsBELIEF-Twin

Thank you for your interest in **CsBELIEF-Twin**!

## Reporting Issues
- Include your Python version, PyTorch version, OS, and the exact command used.
- For reproducibility questions, reference the relevant table (`Table III`–`Table XI`) and JSON log under `outputs/manuscript/`.

## Submitting Pull Requests
1. Fork the repository and create a feature branch (`git checkout -b feat/my-improvement`).
2. Install development dependencies: `pip install -e ".[dev]"`.
3. Add or update unit tests in `tests/test_csbelief_twin.py`.
4. Ensure all tests pass cleanly before opening a PR:
   ```bash
   pytest -v
   ```
5. Preserve physical invariants (exact IAEA radioactive decay, internal mass closure `E_bal < 1e-6`, and non-negative atom pools) across all model changes.
