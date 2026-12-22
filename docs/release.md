# From local package to public research software

This repository is a complete local research preview. It has not been uploaded to GitHub, PyPI or Zenodo.

1. Install the bundled wheel and run the demo. Test a small live run for each provider you intend to advertise. Run `python -m unittest discover -s tests -v`.
2. Review the source, README and measurement documentation. Confirm the package name is available on PyPI and GitHub. Confirm authorship and institutional requirements. The included MIT licence and citation metadata are provisional; replace the contributor placeholder with the appropriate copyright holder and author details before release.
3. Create a GitHub repository and upload the source tree (not raw data, local run directories, credentials or generated private manifests). Add a link to the paper once available. Tag `v0.1.0` after validation.
4. Optionally connect GitHub to Zenodo and archive the tagged release to obtain a DOI. Update `CITATION.cff` and the manuscript software footnote.
5. Build a release locally with `python -m pip wheel --no-deps --no-build-isolation . -w dist` or the standard `python -m build` workflow. Check the distribution and upload to TestPyPI before PyPI. Publication requires your own accounts and explicit action; nothing has been published automatically.

Known limitations: closed-ended categorical responses only; shared complete attribute schema; reference-based stability; one model per analysis; optional bootstrap targets pooled ratios; synchronous inference is sequential; batch orchestration is manual; no automatic cost cap; no cross-model aggregate report or chance-corrected reliability metric in this release. Provider integrations are mock-tested, not live-certified. Do not describe the package as externally validated until independent users have tested it.
