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
