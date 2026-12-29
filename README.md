# Distribution Distance and Performance Shift

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

Do distances between learned feature distributions track changes in classification error?

## Method

Train a small CNN on 3,400 CIFAR-10 images. Compare a 600-image validation reference with 600 test images under nine conditions: no transformation, rotations, brightness changes, and Gaussian noise. Measure sliced Wasserstein distance using 64 fixed projections and biased RBF MMD² using a bandwidth fixed from the reference; compute Spearman correlations against test error.

**Public data:** [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) Consult the original licenses before reuse.

## Results

Spearman correlation is **0.583** for sliced Wasserstein and **0.600** for MMD². Accuracy is **27.5%** without transformation and **17.7%** under noise with standard deviation 0.12.

![Study results](results/01-metric-shift/figure.png)

[Full numerical results](results/01-metric-shift/summary.json)

## Limitations

The nine conditions reuse test images and are not independent. Distances depend on a weak classifier, and correlation does not establish causality or a generally reliable shift detector. No confidence intervals were estimated.

## Reproduce

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 10 training epochs, 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Gretton et al., A Kernel Two-Sample Test](https://jmlr.org/papers/v13/gretton12a.html), 2012.
