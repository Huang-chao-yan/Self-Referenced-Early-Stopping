# A Principled Self-Referenced Early Stopping Approach for Deep Image Prior

**NeurIPS 2026**

Chaoyan Huang, Cheng-Han Huang, Ismail R. Alkhouri, and Rongrong Wang

[NeurIPS / OpenReview](https://openreview.net/forum?id=aagILQC10A) · [arXiv](https://arxiv.org/abs/2605.25299) · [arXiv PDF](https://arxiv.org/pdf/2605.25299)

Research code for our paper on early stopping for Deep Image Prior (DIP).

## Overview

DIP reconstructs an image by fitting a randomly initialized network to the available measurements. As optimization continues, the network can also fit measurement noise, making the stopping iteration important for reconstruction quality.

We view early stopping as a validation problem. An independent noisy reference can provide a validation signal for the reconstruction error. With only one observation available, we construct pseudo-references using channel similarity, held-out pixels, or auxiliary corrupted channels.

## Methods in the paper

| Method | Reference construction | Stopping criterion |
| --- | --- | --- |
| **CSR-ES — Channel-similarity reference** | Select the closest pair of observed channels and validate a reconstructed channel against the other observed channel. The DIP network fits the full RGB observation. | Minimize the cross-channel reference loss. |
| **MR-ES — Mask reference** | Withhold a small set of pixels from the fitting loss and use them for validation. | Minimize the reference loss on the held-out pixels. |
| **ACR-ES — Augmented-channel reference** | Train one network with primary and auxiliary output channels. Compare the auxiliary output with a separately perturbed copy of the observation. | Maximize the residual spectral second moment after burn-in; return the primary reconstruction. |

The added perturbations in ACR-ES are independent of each other, while the corrupted copies share the original observation noise. The independent-reference theory requires independence from the fitted trajectory; the paper discusses the assumptions needed for dependent pseudo-references.

## Available notebooks

These are research notebooks undergoing cleanup for a reproducible release. Their current configurations and analysis cells are described below.

| Notebook | Experiment | Current default |
| --- | --- | --- |
| [`ACR_CSR_natural.ipynb`](ACR_CSR_natural.ipynb) | Natural-image denoising with a six-channel ACR-DIP network; ACR, CSR channel-pair, and WMV analyses. | Gaussian noise, standard deviation 0.26; 5,000 iterations. |
| [`CSR_restoration.ipynb`](CSR_restoration.ipynb) | RGB super-resolution with cross-channel stopping analysis and a WMV comparison. | 8× super-resolution; impulse probability 0.1; 1,000 iterations. |
| [`MRES_natural.ipynb`](MRES_natural.ipynb) | Natural-image denoising with mask-reference validation on the blue channel. | Gaussian noise, standard deviation 0.26; approximately 2% held-out pixels; 5,000 iterations. |
| [`MRES_med.ipynb`](MRES_med.ipynb) | Single-channel MRI denoising with mask-reference validation. | Impulse probability 0.1; 2% of image pixels sampled from the border for validation; 5,000 iterations. |

`MRES` in the filenames refers to **MR-ES**. The optimization code records reconstruction histories used by the later plotting cells to draw PSNR, reference-loss, and stopping-point figures.

A standalone CSR denoising demo and a medical-image ACR demo are being prepared.

## Dependencies

The notebooks import:

- Python, PyTorch, and torchvision;
- NumPy, SciPy, Pillow, pandas, and scikit-image;
- Matplotlib and seaborn;
- JupyterLab or Jupyter Notebook.

The current code uses `torch.cuda.FloatTensor` and requires an NVIDIA GPU with a compatible CUDA-enabled PyTorch installation. Install matching PyTorch and torchvision builds using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

The remaining packages can be installed with:

```bash
python -m pip install numpy scipy pillow pandas scikit-image matplotlib seaborn jupyterlab
```

A version-pinned environment file is not yet included. The dependency list above reflects the source imports and does not establish a tested combination of package versions.

## Running the notebooks

Clone the repository and start Jupyter from its root so that the `third_party` imports and relative image paths resolve correctly:

```bash
git clone https://github.com/Huang-chao-yan/Self-Referenced-Early-Stopping.git
cd Self-Referenced-Early-Stopping
mkdir -p plot_data plot_data_after
jupyter lab
```

Before running a notebook:

1. Set `fname` to an available input image and check `noise_type`, `num_iter`, and `lr`. For super-resolution, also set `factor`.
2. Adjust or remove the notebook's hard-coded `CUDA_VISIBLE_DEVICES` assignment to match the GPUs available to your process. Apply device selection before CUDA initialization and restart the kernel after changing it.
3. Set `savename` to an existing output directory. The command above creates the two directories used by the current notebooks.
4. Address the execution notes below, then run the cells in order from a fresh kernel.

### Input images

The repository currently contains [Set18](Dataset/Set18), [Set14](Dataset/Set14), [T2](Dataset/T2), and [Urban10](Dataset/Urban10) image directories.

| Notebook | Default input path | Included? |
| --- | --- | --- |
| `ACR_CSR_natural.ipynb` | `Dataset/Set14/face.bmp` | No — supply this file or update `fname` to an available RGB image. |
| `CSR_restoration.ipynb` | `Dataset/Urban10/img_093_SRF_2_HR.png` | Yes. |
| `MRES_natural.ipynb` | `Dataset/starfish.png` | No — supply this file or update `fname` to an available RGB image. |
| `MRES_med.ipynb` | `Dataset/T2/00001983.png` | Yes. |

Using a different input image produces a different experiment. The super-resolution scale is set by `factor`, independently of the source image's filename.

### Execution notes

- The final CSV-export cell in `CSR_restoration.ipynb` references an undefined variable `s`. Use `f"summary_{noise_type}.csv"` for the filename, or define an experiment identifier before that cell.
- `ACR_CSR_natural.ipynb` saves a noise-data file before creating its output directory. Create `plot_data/` before running it.
- Some image-resizing code in `third_party/utils/common_utils.py` still uses `Image.ANTIALIAS`. For current Pillow versions, use `Image.Resampling.LANCZOS` in that branch; see [Pillow's migration notes](https://pillow.readthedocs.io/en/stable/deprecations.html).
- Saved notebook outputs may come from earlier configurations. Regenerate the results after changing the image, noise model, seed, or optimization settings.

## Interpreting the results

PSNR and the oracle checkpoint require a clean image for evaluation. The paper's stopping rules are intended to select checkpoints without access to that clean image.

Within a fixed trajectory, **oracle PSNR** is the maximum PSNR over its checkpoints, and **oracle gap** is oracle PSNR minus the selected checkpoint's PSNR. Different training procedures can produce different trajectories and therefore different oracles.

<details>
<summary>Notes on the current experimental implementations</summary>

- The CSR analysis cells in `ACR_CSR_natural.ipynb` and `CSR_restoration.ipynb` enumerate channel pairs and use oracle-PSNR gaps to choose `best_iter`. These are retrospective diagnostics. For the paper's CSR-ES selection rule, choose the channel pair from the noisy observation and the checkpoint from its reference loss, without using PSNR.
- The current ACR spectral function defaults to `alpha=1.0`. The spectral **second moment** in the paper uses squared frequency radius, corresponding to `alpha=2.0` in this function.
- In the ACR notebook's Poisson branch, the auxiliary observations are currently generated from `img_np`, the clean image. A self-referenced experiment must construct them from the observed noisy image, as specified in the paper.
- The natural-image MR notebook masks the blue channel while fitting red and green fully. The medical-image MR notebook samples validation locations from the image border. These are distinct mask configurations.

These details should be reconciled with the paper before treating the current notebook outputs as a reproduction of its final algorithms. Full GPU execution has not been validated as part of this documentation update.

</details>

## Citation

If you use this work, please cite the NeurIPS 2026 conference paper:

```bibtex
@inproceedings{huang2026principled,
  title     = {A Principled Self-Referenced Early Stopping Approach for Deep Image Prior},
  author    = {Chaoyan Huang and Cheng-Han Huang and Ismail R. Alkhouri and Rongrong Wang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=aagILQC10A}
}
```

## Questions

Please open a [GitHub issue](https://github.com/Huang-chao-yan/Self-Referenced-Early-Stopping/issues) with the notebook name, input configuration, package versions, and any error traceback.
