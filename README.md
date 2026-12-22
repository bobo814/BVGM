[README_BVGM.md](https://github.com/user-attachments/files/36714133/README_BVGM.md)
# BVGM: manuscript-aligned reference implementation

This revision is based on the supplied `BVGM_PD.py` and the manuscript
"Boundary-aware Variational Gamut Mapping for Spatially Coherent Image
Reproduction under Target-Gamut Constraints" (BVGM 2). It was prepared
after the reported experiments to resolve differences between the supplied
source and the manuscript. It is not the verified historical experiment
snapshot. Preserve the original source and raw experimental records.
The reported results must be independently checked before representing this
revision as the code that generated the manuscript's tables.

## Requirements and inputs

Python 3.10 or later; NumPy, SciPy, Pillow. Install with
`python -m pip install -r requirements.txt`. Test environment:
NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0.

Supply an sRGB image or a directory of images and a CGATS-style text
characterization file containing LAB_L, LAB_A, LAB_B (D50).
For the manuscript comparison use CRPC4 and CRPC3 separately and the
following ten Kodak Lossless True Color Image Suite scenes:
kodim01, kodim03, kodim05, kodim06, kodim07, kodim08, kodim11, kodim15,
kodim22, kodim23. Put only these images in the input directory.
Third-party datasets are not bundled.

## Usage

Single image:
```sh
python BVGM_PD.py --image kodim23.png --gamut CRPC3.txt --output results/kodim23.png
```
Batch evaluation (run separately for each target):
```sh
python BVGM_PD.py --image_dir Kodak10 --gamut CRPC4.txt --output_dir results/CRPC4
python BVGM_PD.py --image_dir Kodak10 --gamut CRPC3.txt --output_dir results/CRPC3
```

Ablation options (use separate output directories):
- `--no_oklch`: CIELAB constant-hue candidate slices.
- `--no_8neighbor`: 4-neighbor topology.
- `--no_dizenzo`: L-only weighting.
- `--no_8neighbor --no_dizenzo`: both changes.
- `--no_multiscale`: single-scale solver.

Outputs: mapped display PNG, corresponding D50 Lab array (.lab.npy),
fine-scale residuals CSV, per-image metrics and batch mean CSV.
Feasibility is checked on the floating-point Lab array, not on display
RGB after clipping and quantization. This is a convex approximation of
the target gamut, not a test of physical CMYK printability.

## Parameter alignment and changes

| Parameter | Manuscript / revised default |
|---|---|
| Maximum image dimension; resampling | 768; Lanczos |
| CIELAB and OKLCh boundary grids | 101 x 360 |
| OKLCh bisection | 12 steps, chroma interval [0, 0.45] |
| OKLCh candidate lightness offsets | -0.18 to +0.08, 25 samples; clamp to [0.02, 0.99] |
| Chroma safety factor | 0.998 |
| Candidate cost | CIEDE2000 + 0.03 dark-region penalty |
| Dark-region penalty constants | 30, 36 |
| Neighborhood | 8; axial (1, 1), diagonal (1/sqrt(2), 0.5) |
| Chromatic weight; edge scale | 0.50; 8.0 |
| Gradient texture gate | clip(gradient energy / 18, 0, 1) |
| Perceptual weights | inverse-square S_L/S_C, chroma floor 0.45 w_L, mean normalization |
| In-gamut fidelity multiplier | 6.0 |
| Out-of-gamut fidelity multiplier | 0.9 + 1.2 texture gate |
| Displacement regularizer lambda_eff | 0.64 |
| ADMM penalty rho | 2.0 |
| Coarse / fine iterations | 10 / 13 |
| Block relaxation sweeps | 4 per iteration |
| Gamut restoration | 4 inner updates, 28 final updates, margin 2e-6 |
| Centroid contraction safety | 0.998 |

The original class defaults combined lambda_s + lambda_g = 0.36,
whereas its CLI combined 0.52. These have been replaced by the single
manuscript weight 0.64. The original 1.6 + 1.4 texture multiplier has
been replaced by 0.9 + 1.2. Source membership, rather than equality
of target and source, determines in-gamut fidelity and zero target
displacement. The original 20-iteration control implied 10/13 only
in multiscale mode; these two budgets are now explicit.
The edge-weight floor of 1e-4 is removed to match the written
exponential expression. The restoration budget for candidate and
coarse-level targets is explicitly set to 28; the manuscript does
not separately specify these budgets. For the hue-space ablation,
the original [-20, 8] CIELAB lightness offsets are retained; the
Lab LUT is used, and the restored-source candidate is included
in both variants. The 20 iterations of the original single-scale
solver are retained as a configurable ablation convention, not a
verified manuscript setting. Candidate construction is chunked to
reduce peak memory; local absolute paths are removed.

## Measurement conventions and limits

The original evaluation implementations are retained: mean CIEDE2000
and Color-SSIM on Lab, SSIM and GMSD on saved-image RGB values via
the inherited gamma-encoded weighted grayscale conversion. Color-SSIM
uses channel ranges 100/200/200 and weights 0.5/0.25/0.25.
The inherited GMSD uses NumPy finite differences and constant 0.0026;
it is not an exact implementation of the original published
Prewitt/downsampling GMSD protocol. SSIM uses SciPy Gaussian filtering
(sigma 1.5, default support and reflect boundary mode). These
implementation details should be checked against the actual historical
evaluation protocol and clarified in the manuscript if necessary.
The neutral-anchor assumption and monotone feasible radial interval for
boundary estimation are limitations; final half-space restoration
enforces membership in the modeled hull.

Only BVGM and its configurable ablations are included, not baseline
implementations, original evaluation data or observer judgments.
Runtime excludes LUT construction, file I/O and evaluation; it is
not validated against the manuscript's workstation timings.

## Validation performed for this revision

Python syntax checks and synthetic 64 x 64 RGB image / synthetic convex
Lab gamut tests passed, including single-image, batch, and combined
ablation execution. The synthetic Lab outputs were finite with zero
outside pixels; there were 13 fine iterations for full BVGM and 20 for
the single-scale ablation. The actual Kodak/CRPC3/CRPC4 experiments
were not rerun, and manuscript numerical values remain unverified.
