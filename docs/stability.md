# API stability and releases

## What is public

The public API is every name a package exports in `__all__`: `commoditiesq` itself and its
subpackages (`commoditiesq.pricing`, `commoditiesq.risk`, ...). Modules and names starting with
an underscore, and anything not exported, can change in any release.
`tests/api_snapshot.txt` records the public names. The test suite fails when a name is removed,
and also when one is added until the snapshot is regenerated, so every API change is reviewed.

## Versions

Versions follow [Semantic Versioning](https://semver.org/). While the version is 0.x, a minor
release (0.2 to 0.3) may change the API, but only after the deprecation below. Patch releases
only fix bugs. From 1.0, removals wait for a major release.

## Deprecation

A public name is deprecated for at least one minor release before it is removed. While
deprecated it keeps working and warns with `FutureWarning`, which end users see by default. The
warning says when it was deprecated, when it goes and what to use instead
(`commoditiesq.core.deprecation.deprecated`). The changelog lists every deprecation under
"Deprecated" and every removal under "Removed".

## Releasing

1. Move the changelog's Unreleased entries under the new version, and bump `version` in
   `pyproject.toml`.
2. Tag the commit (`git tag v0.2.0`) and push the tag.
3. Run the **release** workflow by hand. It builds the sdist and the wheels as artifacts.
   Uploading to PyPI is a separate box, `publish`, and it refuses while `pyproject.toml` still
   has the `Private :: Do Not Upload` classifier. Remove that classifier only when the package
   goes public, and register the workflow as a PyPI trusted publisher first, so no token is
   stored in the repository.
4. The **docs** workflow builds the site as an artifact. Deploying to GitHub Pages is its own
   box, `deploy`. On most GitHub plans a Pages site is public even for a private repository,
   so leave it unticked while the project is private.
