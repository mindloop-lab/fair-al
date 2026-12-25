# FAIR-AL · cmpb-rev3-v1.0.3

This release adds offline checks for the third revision of CMPB-D-26-04362.
The R2 software and its aggregate results are retained. The new material
covers planned stops, update timing, the fixed-state Pareto comparison,
the distance-ranking ablation, ties, and the coded-label example.

**For the shortest verification path**, download `FAIRAL_R3_S9_Code_v2_4_3.zip` from the assets below.
Extract it and run `python verify_r3.py --compare` in the folder containing
`README.md` with Python 3.10 or later. Expected last line is
`Expected output matched.` No extra packages, network access or fitting are needed.

S9 ZIP SHA-256

```text
06ccbdccdba4966df90bcf9b2b77d3fb982161ae6fac453d0359dab3f873a06d
```

The full source asset `FAIR-AL_cmpb-rev3-v1.0.3_source.zip` includes this exact ZIP in `artifacts/`
and its readable contents under `s9/`. From the root of the source tree, run
`python verify_release.py` to compare both copies. The separate asset
`SHA256SUMS` covers the two downloadable ZIPs. The manifest inside the source
tree covers individual repository files.

The checks use aggregate records. Participant-level inputs, individual predictions,
selection indices and unlicensed adapters are excluded. Rerunning the original
feature-based training requires separately authorized inputs. The checks quantify
selection behaviour and do not establish a clinical benefit.

Software and documentation are distributed under Apache-2.0 and the authors'
original aggregate results under CC BY 4.0. The original [R2 release](https://github.com/mindloop-lab/fair-al/releases/tag/cmpb-rev2-v1.0.2)
remains available at [its version DOI](https://doi.org/10.5281/zenodo.24628009).
