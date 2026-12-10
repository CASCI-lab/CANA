# Releasing CANA

| Trigger | What happens |
|---------|----------------|
| Push (non-tag) | Quick Test (Linux, latest Python, pytest) |
| Pull request | Full Test (Linux, Python 3.10–3.14, pytest) |
| Tag push alone | Nothing publishes |
| GitHub **prerelease** | Wheels + sdist → **TestPyPI** |
| GitHub **full release** | Same build → **PyPI** |

Versions come from git tags (`setuptools_scm`).

## Workflow

1. Merge with Quick/Full tests green.
2. Tag an RC and push it, e.g. `v1.0.3rc1`.
3. Create a GitHub **prerelease** from that tag (Generate release notes) → TestPyPI.
4. Verify the build and a TestPyPI install.
5. If no code fix is needed, add a **second tag on the same commit**, e.g. `v1.0.3`, and create a **full** release → PyPI.
6. If a fix is needed, commit it, then cut a new RC (and later a new final tag). Do not force-move an existing tag.

```text
commit abc123
  ├── v1.0.3rc1   (prerelease → TestPyPI)
  └── v1.0.3      (full release → PyPI)
```

Do not edit a prerelease into a full release and expect CI to publish again — `release: published` often does not re-fire.
