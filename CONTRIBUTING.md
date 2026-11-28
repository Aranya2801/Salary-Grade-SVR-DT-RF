# Contributing

Issues and PRs are welcome. Before opening a PR:

```bash
pip install -r requirements.txt ruff
ruff check salarygrade experiments tests
pytest -q
```

If a change affects results, rerun `python experiments/run_experiments.py`
and commit the updated files in `results/` with it, so the README and the
numbers stay in sync.
