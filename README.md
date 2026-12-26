# The DOLFINx tutorial

Author: Jørgen S. Dokken

This is the source code for the dolfinx-tutorial [webpage](https://jorgensd.github.io/dolfinx-tutorial/stable).
If you have any comments, corrections or questions, please submit an issue in the issue tracker.

## Versions of the webpage

The webpage has a version switcher, and a version of the tutorial for:

- `stable`: the newest release, where the webpage (and any link from before it had versions) leads.
- `main`: the `main` branch, built against DOLFINx nightly. It is rebuilt on every push to `main`.
- `vX.Y`: each minor release from the one set in [docs-versions.toml](.github/docs-versions.toml), built from its newest `vX.Y.Z[.postN]` tag.

A release is made by pushing a tag `vX.Y.Z` on `main`: the [deploy workflow](.github/workflows/deploy.yml) builds and tests it in the image `ghcr.io/fenics/dolfinx/lab:vX.Y.0` (which can be overridden in [docs-versions.toml](.github/docs-versions.toml)), and `stable` moves to it.
Every build is tested, and only published if its tests pass; otherwise the version keeps its previous build.
Each version is built once, and its HTML is kept in the [`docs-archive`](https://github.com/jorgensd/dolfinx-tutorial/releases/tag/docs-archive) release, which must not be deleted.
A tag that fails to build or test gets a `.failed` mark there, and isn't built again until the mark is deleted (a build that didn't finish for other reasons, such as a cancelled job, is tried again on the next run).
To rebuild a release, delete its tarball (or mark) from that release and run the deploy workflow.

For pull requests, the [test workflow](.github/workflows/tests.yml) runs the tests and builds the book against DOLFINx nightly, and also in the image of a DOLFINx release: the one that the version in [pyproject.toml](./pyproject.toml) is for, or the newest tagged release if that is a development version (`X.Y.Z.devN`).

## Releasing

Versions are managed with [bump-my-version](https://callowayproject.github.io/bump-my-version/), configured in [pyproject.toml](./pyproject.toml). It keeps the version, the DOLFINx image in [docker/Dockerfile](docker/Dockerfile) and the tutorial image used by Binder in [Dockerfile](Dockerfile) in sync. Each bump makes a commit, so start from a clean working tree. `bump-my-version show-bump` previews what each bump gives.

1. On a branch, run `bump-my-version bump release` (`0.13.0.dev0 -> 0.13.0`) and open a pull request. Its tests and book build also run in the image of that DOLFINx release.
2. Merge it, and tag the merged commit on `main` (the bumps don't tag):

   ```bash
   git switch main && git pull
   git tag v0.13.0
   git push origin v0.13.0
   ```

   The tag builds and tests the webpage, and then starts a "Publish book" run on `main` that publishes it. It also publishes the docker image. Binder doesn't work from the merge until that image is published, so tag right away.
3. In a new pull request, run `bump-my-version bump minor` (`0.13.0 -> 0.14.0.dev0`).

The upper bound on `fenics-dolfinx` in [pyproject.toml](./pyproject.toml) is raised by hand. It must allow DOLFINx nightly, so raise it as soon as nightly moves to a new minor version (`<0.15.0` when nightly is `0.14.0.dev0`), or installing the tutorial there fails.

For a patch release, use `bump patch` (`0.13.0 -> 0.13.1.dev0`) instead of `bump minor`, and then `bump release`.

## Contributing

If you want to contribute to this tutorial, please make a fork of the repository, make your changes, and test that the CI passes.

Alternatively, if you want to add a separate chapter, a Jupyter notebook can be added to a pull request, without integrating it into the tutorial. If so, the notebook will be reviewed and modified to be included in the tutorial.

Any code added to the tutorial should work in parallel. If any changes are made to `ipynb` files, please ensure that these changes are reflected in the corresponding `py` files by using [`jupytext`](https://jupytext.readthedocs.io/en/latest/faq.html#can-i-use-jupytext-with-jupyterhub-binder-nteract-colab-saturn-or-azure):

## Building the book and running code

The book is built using [jupyterbook](https://jupyterbook.org/). The following environment variables should be set if you want to build the book

```bash
PYVISTA_OFF_SCREEN=false
PYVISTA_JUPYTER_BACKEND="html"
JUPYTER_EXTENSION_ENABLED=true
LIBGL_ALWAYS_SOFTWARE=1
```

If you run the tutorial using `jupyter-lab`, for instance through `conda`, one should set the following environment variables

```bash
PYVISTA_OFF_SCREEN=false
PYVISTA_JUPYTER_BACKEND="trame"
JUPYTER_EXTENSION_ENABLED=true
LIBGL_ALWAYS_SOFTWARE=1
```

If you use docker to run your code, you should set the following variables:

```bash
docker run -ti -e DISPLAY=$DISPLAY -e LIBGL_ALWAYS_SOFTWARE=1 -e PYVISTA_OFF_SCREEN=false -e PYVISTA_JUPYTER_BACKEND="trame" -e JUPYTER_EXTENSION_ENABLED=true --network=host -v $(pwd):/root/shared -w /root/shared  ....
```

To run python scripts, either choose `PYVISTA_OFF_SCREEN=True` to get screenshots, or render interactive plots with `PYVISTA_OFF_SCREEN=False`

```bash
python3 -m jupytext --sync  */*.ipynb --set-formats ipynb,py:light
```

or

```bash
python3 -m jupytext --sync  */*.py --set-formats ipynb,py:light
```

Any code added to the tutorial should work in parallel.

To strip notebook output, one can use pre-commit.

```bash
pre-commit run --all-files
```

## Dependencies

It is advised to use a pre-installed version of DOLFINx, for instance through conda or docker. Remaining dependencies can be installed with

```bash
python3 -m pip install --no-binary=h5py --no-build-isolation -e .
```

# Docker images

Docker images for this tutorial can be found in the [packages tab](https://github.com/jorgensd/dolfinx-tutorial/pkgs/container/dolfinx-tutorial)

The tag `vX.Y.Z` is the image of a release, `release` (and `latest`) that of the newest one, and `main` that of the `main` branch.

Additional requirements on top of the `dolfinx/lab` images can be found at [Dockerfile](docker/Dockerfile) and [pyproject.toml](./pyproject.toml)

##

An image building DOLFINx, Basix, UFL and FFCx from source can be built using:

```bash
docker build -f ./docker/Dockerfile -t local_lab_env .
```

from the root of this repository, and run

```bash
 docker run --rm -ti -v $(pwd):/root/shared -w /root/shared  --init -p 8888:8888 local_lab_env
```

from the main directory.
