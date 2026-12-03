# Antenna pattern data

| Folder | Cases | Contents |
| --- | ---: | --- |
| `generated/` | 10,000 | Two cuts, SH coefficients, and a 3-D reference per case |
| `hfss/` | 60 | Two cuts and a 3-D reference per case |
| `hfss_before_alignment/` | 5 of the HFSS cases | 3-D patterns in the antenna coordinate frame |

The data files occupy approximately 5.6 GB. Files belonging to the same case
share the `sample_NNNNNN` prefix. See the [training and evaluation instructions](../README.md#training)
for commands and configuration.

## Input cuts

`*_cut_phi0.txt` and `*_cut_phi90.txt` are headerless text tables with 361 rows
and two columns: signed angle in degrees, from -180 to +180, and normalized
linear field magnitude. Both cuts use the full-sphere pattern's peak as their
normalization factor.

The signed angles correspond to these azimuth planes; the polar angle is the
absolute value of the signed angle:

| Cut file | Positive angles | Negative angles |
| --- | --- | --- |
| `*_cut_phi0.txt` | phi = 0 degrees | phi = 180 degrees |
| `*_cut_phi90.txt` | phi = 90 degrees | phi = 270 degrees |

## SH coefficients

Each `*_coeffs.txt` file contains comment headers marked with `#`, followed by
three columns: degree `l`, order `m`, and real coefficient `c_hat`. The header
`L_used` specifies the truncation degree. The real SH basis is defined in the
paper.

## Full-sphere references

Each `*_3D.npz` file contains a float64 array named `amplitude`, with shape
`(181, 360)`. Rows correspond to theta = 0,...,180 degrees, and columns to
phi = 0,...,359 degrees. Values are normalized linear field magnitudes with
a peak of one.

For example, from the repository root:

```python
import numpy as np

with np.load("data/generated/sample_000001_3D.npz", allow_pickle=False) as data:
    amplitude = data["amplitude"]
```

## HFSS coordinate frames

For the five electronically scanned cases, coordinate rotation and
interpolation align the direction of maximum radiation with +z. Their 3-D
references and cuts in `hfss/` use this aligned frame for evaluation.

`hfss_before_alignment/` contains the five patterns in the antenna coordinate
frame, with their tilted beams (see Section IV-D of the paper). Each
`*_3D.npz` file stores a normalized float64 `amplitude` array on the grid
described above. Filenames match the
corresponding aligned patterns in `hfss/`.

## License

The data are licensed under [CC BY 4.0](LICENSE).
Copyright (c) 2026 Yuanzhi Liu and Costas D. Sarris.
Please cite the [associated article](../README.md#citation) when using the data.
