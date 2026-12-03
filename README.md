# 3-D Antenna Pattern Reconstruction: Dataset and Neural Network

This repository provides the datasets and neural network training and test
code for reconstructing 3-D antenna radiation patterns from two orthogonal
2-D cuts. The method is described in
[Reconstruction of 3-D Antenna Radiation Patterns From 2-D Cuts via Deep Learning of Spherical Harmonic Coefficients](https://ieeexplore.ieee.org/document/11822036),
published in *IEEE Transactions on Antennas and Propagation*.

This work was carried out by Yuanzhi Liu and Costas D. Sarris at the
Edward S. Rogers Sr. Department of Electrical and Computer Engineering,
University of Toronto, Toronto, ON, Canada.

## Background

Complete 3-D radiation patterns are important for antenna characterization
and wireless system analysis. However, antenna datasheets often provide only
two orthogonal 2-D cuts. This work reconstructs the 3-D pattern from these cuts using a spherical harmonic (SH) representation.

The method first computes initial SH coefficients from the input cuts by
solving a Tikhonov-regularized least-squares problem. A compact convolutional
neural network then predicts a residual correction to the coefficients. The
resulting coefficients can be used to compute the 3-D pattern at the desired
angular resolution. The repository includes 10,000 patterns generated using
the pattern multiplication principle for training, validation, and testing,
along with 60 independent HFSS cases for evaluating reconstruction accuracy.

## Contents

```text
src/              Training and evaluation code
configs/          Training and evaluation configurations
data/             10,000 generated patterns and 60 HFSS test cases
requirements.txt  Python dependencies
```

See [data/README.md](data/README.md) for the file formats and HFSS coordinate
conventions. All required data are included. No pretrained weights are provided.

## Installation

Use Python 3.9 through 3.12. Run the commands from the repository root:

```bash
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA environment.
The default `device: auto` uses CUDA when available and otherwise runs on the CPU.

## Training

Edit [configs/config.json](configs/config.json), then run:

```bash
python src/train.py --check-data
python src/train.py
```

Training uses AdamW with a fixed learning rate. The default seed is 123.
`split_ratios` specifies the training, validation, and test fractions, in that
order; the defaults give 7,000, 2,000, and 1,000 samples. The seed controls the
sample split, model initialization, and training randomness.

Preprocessing data are cached in `cache/`. Each run saves its checkpoint,
configuration, sample assignments, loss history, summary, and predicted
coefficients under `results/run_YYYYMMDD_HHMMSS/`. Keep `model.pt`, `config.json`,
and `splits.json` together when moving a trained model.

## Evaluation

Set the checkpoint in
[configs/evaluation_config.json](configs/evaluation_config.json), or pass it
on the command line:

```bash
python src/evaluate.py --checkpoint results/<run>/model.pt
```

Replace `<run>` with your training run's directory name. The `dataset` setting
accepts `generated` (the saved test subset), `hfss` (all 60 HFSS cases), or
`both` (the default). Set `max_cases` to 0 to evaluate all selected cases.
Use `--check-data` to check file paths, or `--max-cases N` to evaluate a subset.

Evaluation reports pattern MAE in linear magnitude and in dB. For the generated
test set, it also reports coefficient MSE. Results are saved under
`results/<run>/evaluation/<dataset>/`: `per_case.csv`, `summary.txt`, and SH
coefficient files in `predictions/` and `baseline/`. Rerunning evaluation in
the same directory overwrites its reports.

Paths inside the JSON configurations are relative to the repository root.
Command-line paths are relative to the current working directory. Both scripts
accept `--config path/to/config.json` to select another configuration.

## Citation

If you use this code or dataset in your research, please cite:

Yuanzhi Liu and Costas D. Sarris, "Reconstruction of 3-D Antenna Radiation
Patterns From 2-D Cuts via Deep Learning of Spherical Harmonic Coefficients,"
*IEEE Transactions on Antennas and Propagation*, 2026.
[DOI 10.1109/TAP.2026.3757133](https://doi.org/10.1109/TAP.2026.3757133).

A BibTeX entry is provided in [CITATION.bib](CITATION.bib).

## Acknowledgment

This work was supported by the Natural Sciences and Engineering Research Council of Canada (NSERC).

## Contact

Yuanzhi Liu: [yuanzhi.liu@alumni.utoronto.ca](mailto:yuanzhi.liu@alumni.utoronto.ca)

## License

- Code and documentation outside `data/`: [MIT License](LICENSE).
- Dataset and accompanying files under `data/`: [CC BY 4.0](data/LICENSE).

When sharing the data, please credit Yuanzhi Liu and Costas D. Sarris, link to CC BY 4.0,
and indicate any changes.
