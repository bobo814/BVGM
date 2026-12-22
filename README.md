[README.md](https://github.com/user-attachments/files/36714371/README.md)
# BVGM

Boundary-aware Variational Gamut Mapping (BVGM) — reference implementation.

## Requirements

- Python 3.10 or later
- NumPy
- SciPy
- Pillow

Install the dependencies:

```bash
python -m pip install numpy scipy pillow
```

## Input files

- An sRGB image or a directory of sRGB images.
- A target gamut characterization file in CGATS text format containing the D50 CIELAB columns `LAB_L`, `LAB_A` and `LAB_B`.

Input images and characterization datasets must be prepared separately.

## Usage

Process a single image:

```bash
python BVGM_PD.py --image kodim23.png --gamut CRPC3.txt --output results/kodim23.png
```

Process a directory of images:

```bash
python BVGM_PD.py --image_dir Kodak10 --gamut CRPC4.txt --output_dir results/CRPC4
```

Replace the example paths with the locations of your own files.

Optional arguments:

| Argument | Description |
| --- | --- |
| `--no_oklch` | Use CIELAB constant-hue target selection. |
| `--no_8neighbor` | Use a 4-neighbor topology. |
| `--no_dizenzo` | Use lightness-only edge weighting. |
| `--no_multiscale` | Use single-scale optimization. |

To view all available arguments:

```bash
python BVGM_PD.py --help
```

## Output

The program saves the mapped PNG images, corresponding D50 CIELAB arrays, optimization residuals and image-quality metrics. Gamut membership is evaluated on the floating-point CIELAB arrays.
