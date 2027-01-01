# Third-Party Components

The repository-level MIT License covers only software authored for this repository. The components listed below remain governed by their own licenses and upstream terms.

## KaMIS

- Upstream: https://github.com/KarlsruheMIS/KaMIS.git
- Repository location: `external/KaMIS`
- Version tag: `v3.2`
- Pinned commit: `78d065d3087dc590e887c0aa3c608b5cafd30ac6`
- License: MIT; see `external/KaMIS/LICENSE`
- Local modifications: none

KaMIS is tracked as a Git submodule rather than copied into this repository.
Its pinned revision contains the nested KaHIP submodule used by KaMIS:

- Upstream: https://github.com/KaHIP/KaHIP
- Repository location: `external/KaMIS/mmwis/extern/KaHIP`
- Pinned commit: `b6bedee5fdef49108ad8400389497192b6b23f64`

Initialize all third-party sources with:

```bash
git submodule update --init --recursive
```


## RS-repair provenance and unresolved permission

Code and ACS/COMPAS artifact inputs were inherited/adapted from
[louisja1/RS-repair](https://github.com/louisja1/RS-repair), the artifact for
*The Cost of Representation by Subset Repairs*. No explicit upstream software
license has been established for the version used here. Public availability on
GitHub alone does not supply a license to redistribute or relicense that code.

Removing representation-constraint support is a functional refactor, not an
independent reimplementation or a resolution of upstream permissions. This
notice records provenance; it is not a permission grant. The repository-level
MIT license must not be interpreted as relicensing inherited upstream material.
The original project and Git history are retained; this local migration does
not alter previously submitted or published copies.
