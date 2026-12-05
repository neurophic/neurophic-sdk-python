# Neurophic Python SDKs

Official Python packages for the [Neurophic](https://neurophic.ai) memory API. Each package in this repository is versioned and released on its own.

| Package | PyPI | Documentation |
|---|---|---|
| [`neurophic`](packages/neurophic) | [`neurophic`](https://pypi.org/project/neurophic/) | [neurophic.ai/docs/sdk/python](https://neurophic.ai/docs/sdk/python) |
| [`neurophic-openai-agents`](packages/neurophic-openai-agents) | [`neurophic-openai-agents`](https://pypi.org/project/neurophic-openai-agents/) | [neurophic.ai/docs/integrations/openai-agents](https://neurophic.ai/docs/integrations/openai-agents) |

## Installation

```bash
pip install neurophic
```

Requires Python 3.10+.

## Development

Each package is a complete project with its own lock file. Work from the package's folder:

```bash
cd packages/neurophic
uv sync
uv run ruff check && uv run ruff format --check
uv run mypy
uv run pytest
```

Style is shared through the root `ruff.toml`; mypy and pytest are configured per package.

## Releasing

A package's folder under `packages/` must be named exactly as its distribution on PyPI; the release workflow uses the folder name to find the package and check its version.

Bump the package's version and changelog, then tag `<package>-v<version>`, for example `neurophic-v0.1.0`, and publish a GitHub release from the tag. The release workflow checks the tag against the version in the code, runs the tests, builds that package and publishes it to PyPI.

## License

MIT
