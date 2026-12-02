# Publishing mergeguard

## 0. Personalise (2 minutes)
Replace `YOUR NAME`, `you@example.com` and `YOUR_GITHUB` in `pyproject.toml` and `LICENSE`.

## 1. Test locally
```bash
pip install -e ".[dev]"
pytest && ruff check .
```

## 2. Dry run on TestPyPI (recommended for a first package)
```bash
python -m build
twine check --strict dist/*
twine upload --repository testpypi dist/*      # needs a test.pypi.org account + API token
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple pandas-mergeguard
```

## 3. Real release: option A, by hand
```bash
twine upload dist/*                            # needs a pypi.org API token
```

## 3. Real release: option B, automatic from GitHub (recommended long-term)
1. Push the repo to `github.com/<you>/mergeguard`.
2. On pypi.org: Account -> Publishing -> **Add a pending publisher**
   (project `pandas-mergeguard`, workflow `publish.yml`, environment `pypi`).
3. On GitHub: Settings -> Environments -> create `pypi`.
4. Create a GitHub Release tagged `v0.1.0`. The workflow builds, checks and uploads it.

## Future releases
Bump `__version__` in `src/mergeguard/__init__.py`, update `CHANGELOG.md`, then cut a new release.
