# Distribution distance and performance shift

An exploratory, CPU-based study of whether distances between learned image features track classification error. This is not a validated shift detector.

## Design

The original [pilot](results/01-metric-shift/summary.json) is preserved. The extension trains the same small CNN five times, with seeds 2026–2030. Each run draws a stratified sample of 4,000 CIFAR-10 training images, splitting it into 3,400 training and 600 disjoint reference images; a separately sampled, stratified 600-image CIFAR-10 test subset is used for all conditions within that run. Samples overlap across seeds. The CNN is trained for 10 epochs with Adam; no augmentation is used.

We compare clean images, rotations of 10°, 20°, and 30°, brightness factors 0.6 and 1.4, and Gaussian noise with standard deviations 0.04, 0.08, and 0.12 on the [0,1] scale. Transforms reuse the same test images. Noise uses the pilot's fixed random seed 2026 and clipping to valid pixel values. Labels are assumed unchanged by these image transforms, an imperfect assumption for severe changes.

For each model, the reference and shifted images are encoded by the network's 64-dimensional penultimate layer. We compute sliced Wasserstein-1 using 64 fixed random unit projections, and biased RBF MMD² using the median nonzero pairwise reference distance as bandwidth. For each run, Spearman's rank correlation compares the nine condition-level distances with error. The clean condition still compares *different* reference and test samples and therefore need not have zero distance.

We also calculate shifted-minus-clean accuracy and a 95% percentile bootstrap interval, using 2,000 resamples of the **paired test images**, separately for each run and condition. These intervals are conditional on the fitted model and selected data; they are not intervals for training-seed or population uncertainty, and are not adjusted for multiple comparisons. The full JSON records each interval.

Finally, a deliberately hypothetical cyclic relabeling replaces each clean label `y` by `(y + 1) % 10` while keeping the inputs and predictions unchanged. It illustrates the limitation of any input-only distance: labels can change without input features changing. It is not a claim that CIFAR-10 has undergone a realistic label shift, and is excluded from the correlations.

## Results

The original pilot reported Spearman ρ = 0.583 (sliced Wasserstein) and 0.600 (MMD²), with clean accuracy 27.5% and noise-0.12 accuracy 17.7%. Its [figure](results/01-metric-shift/figure.png) and measurements remain unchanged.

| Seed | Clean accuracy | Noise 0.12 accuracy | ρ: sliced Wasserstein | ρ: MMD² |
|---:|---:|---:|---:|---:|
| 2026 | 27.7% | 18.3% | 0.619 | 0.594 |
| 2027 | 33.0% | 18.7% | 0.867 | 0.850 |
| 2028 | 33.3% | 23.7% | 0.728 | 0.728 |
| 2029 | 32.3% | 22.7% | 0.917 | 0.917 |
| 2030 | 29.5% | 21.5% | 0.533 | 0.533 |

Across these overlapping runs, correlations are positive but vary substantially. Accuracy under noise 0.12 decreased in every run; for seed 2026, the paired change was −9.3 percentage points (bootstrap 95% interval −12.5 to −6.0 points). A larger distance does not guarantee a worse outcome: for seed 2030, brightened accuracy was 31.0%, versus 29.5% clean (paired change +1.5 points, interval −1.3 to +4.5). Under the hypothetical cyclic relabeling, clean-prediction accuracy was 6.0–9.7%, despite unchanged input features and distances.

![Repeated-seed conditions and distance versus error](results/02-repeated-seeds/figure.png)

[All repeated-run measurements and environment](results/02-repeated-seeds/summary.json)

## Interpretation and limitations

This is one dataset, one weak architecture, small training and test samples, and a narrow, hand-selected set of synthetic shifts. The conditions share images, and seeds have overlapping data; neither the 45 plotted points nor the five runs should be treated as independent population draws. Correlations across selected conditions are descriptive, not evidence of causality or a calibrated detection threshold. Encoder scales and MMD bandwidths differ across models, so distances pooled across seeds are not necessarily directly comparable. MMD is a biased finite-sample estimator; the sliced estimate depends on random projections. Clean CIFAR test images are not a perfect replica of the reference set.

Only accuracy is evaluated; the study does not assess calibration, statistical detection power, or whether the distances predict errors on new types of shift. Bootstrap intervals do not account for model training or sampling the reference set. The hypothetical relabeling changes the evaluation target artificially and is included as a mathematical stress test, not a real-world experiment. Different hardware or library versions may produce numerically different outputs.

## Reproduce

The public [CIFAR-10 parquet files](https://huggingface.co/datasets/uoft-cs/cifar10) are not committed. Consult the dataset's terms before reuse. `download_data.py` checks the recorded SHA-256 digests and rejects changed files. If the files are already available locally, place them in `data/` with the names in `common.py`; no network access is needed for the study itself.

With Python 3.12 and the packages pinned in `requirements.txt`:

```bash
python download_data.py  # only if data are not already available
python -m unittest -v
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 python replication.py --output reproductions --threads 3
```

The command writes `reproductions/02-repeated-seeds/summary.json` and `figure.png` and refuses to overwrite a nonempty result directory. It records dataset digests, package and Python versions, platform, seeds, sample sizes, epoch count, bandwidths, distances, correlations and intervals. `study.py --output reproductions` separately reproduces the original pilot. Data and model weights are not included; weights are regenerated during each run.

## Reference

Gretton et al., [A Kernel Two-Sample Test](https://jmlr.org/papers/v13/gretton12a.html), 2012.
