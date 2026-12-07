# CLAUDE.md — caption-audit

A CLI that finds the tokens fused with a LoRA trigger word in a caption dataset.
Standard library only: no runtime dependencies. `README.md` is the user's page.
All code and docs are in English.

## Development environment

Development and tests run in a throwaway container of uv's image with the repo
mounted at `/work`. The venv lives in the container (`UV_PROJECT_ENVIRONMENT`), so
nothing is installed or cached in the repo or on the host. pip is not used.
`requires-python` is `>=3.10`: the dev tools' known vulnerabilities (pytest's
CVE-2025-71176, fixed in 9.0.3) are fixed only in releases that need 3.10.

```bash
docker run --rm -it -v "$PWD":/work -w /work \
  -e UV_PROJECT_ENVIRONMENT=/venv -e PYTHONDONTWRITEBYTECODE=1 \
  ghcr.io/astral-sh/uv:0.13.13-python3.14-trixie-slim bash
```

Inside it:

```bash
uv run --locked --extra dev pytest -q -p no:cacheprovider   # tests
uv run --locked --extra dev ruff check --no-cache .          # lint
uv audit --locked --preview-features audit-command           # known vulnerabilities in uv.lock (OSV; needs the network)
uv lock                        # after a dependency change; uv.lock is committed
uv build                       # build wheel + sdist into dist/
```

The gate of a change is the tests and ruff, plus the audit whenever `uv.lock`
changes. CI (`.github/workflows/ci.yml`) runs them on every push to `main` and
pull request, and also checks the built wheel end to end.

## Release

The version is in two places, `pyproject.toml` and `caption_audit/constants.py`
(`VERSION`), and both change together. Publishing a GitHub Release `vX.Y.Z` runs
`.github/workflows/publish.yml`, which checks the tag against `pyproject.toml` and
uploads to PyPI (trusted publishing).
