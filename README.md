# CGLR: Consistency-Gated Online Learning-Rate Controller (AAAI 2027)

## Authors

<div align="center">

Teodor Alexandru Szente · Cristian Sminchisescu

Institute of Mathematics of the Romanian Academy · Lund University

</div>

---

CGLR is a learning-rate controller wrapped around Adam. Methods that estimate the distance to the solution use that estimate to set the learning rate; CGLR instead uses it to measure whether the parameters have been moving in a consistent direction, and combines this with the trend of the training loss to control a single global step-size scale online. This repository accompanies the AAAI 2027 paper and contains the optimizer, a small example, and the extended version of the paper with all proofs.


## Repository Layout
```
cglr.py         # The CGLR optimizer
train.ipynb     # MNIST example: CGLR vs. Adam, with step-size and loss curves
extended.pdf    # Extended version of the paper
LICENSE
```

## Results & Analysis

The paper evaluates CGLR with the default constants on nine tasks: CIFAR-10 (ResNet-50, VGG-11, ViT), CIFAR-100 (DenseNet), ImageNet (ResNet-50, ViT-Tiny), Shakespeare (nanoGPT), GPT-2 pretraining, and a Llama-3.2-1B fine-tune. Full results, ablations of the two gate inputs, sensitivity to `m` and `eta_max`, and the analysis of the logged gate decisions are in the paper and in `extended.pdf`.

## Citation

If you use CGLR in academic work, please cite:

```bibtex
@inproceedings{szente2027cglr,
  title={CGLR: Consistency-Gated Online Learning-Rate Controller},
  author={Szente, Teodor Alexandru and Sminchisescu, Cristian},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## Licensing

The code is released under the MIT License; see `LICENSE`.

---

For the proofs and further details, see `extended.pdf`.
