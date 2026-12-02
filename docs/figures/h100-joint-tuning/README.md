# H100 joint tuning results

![Total tuning time and kernel execution time on unseen lengths](h100-joint-tuning.png)

On an H100, joint tuning reduced the median time to tune three BERT operators across 128 sequence lengths from 263.4 s to 48.8 s (81%).
On the 120 unseen lengths, its kernels took 99.1% of the per-shape baseline’s execution time (geometric mean), with zero additional tuning trials.
