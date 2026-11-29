# Decisions

**D1. One model for the three datasets in the main phase.** ResNet-18 (CIFAR form) is a strong standard model
on all three; using one model keeps the comparison between encodings the only variable. "Best CNN" in the
strict sense (Wide ResNet, heavy augmentation) is covered by the `wide` phase on CIFAR-10 for four encodings,
because it costs about eight times more per epoch.

**D2. The encoding replaces the input, nothing else changes.** Bit planes are fed as zeros and ones, without
normalisation (batch normalisation follows the first convolution). The first convolution has more input
channels for wider encodings; this adds at most 0.1 % parameters.

**D3. No validation split.** The schedule is fixed (number of epochs per dataset), nothing is tuned per
encoding and the last epoch is reported, so no data is needed for selection. The best test epoch is in the
records as `best_test_acc_log_only` and is not reported.

**D4. Same hyper-parameters for every encoding.** They are a standard recipe for the original images. An
encoding might do a little better with its own learning rate; that is not tested.

**D5. Augmentation before the encoding.** Crop and flip act on the integer image, so every encoder sees real
pixel values and per-image encoders (`otsu`, `agt`) see the augmented image, as they would in a Tsetlin
machine pipeline.

**D6. Quantile thermometer.** Thresholds are equal-frequency per colour channel (not per pixel position),
fitted on training pixels above the channel minimum: most MNIST pixels are 0, and plain quantiles would put
every threshold at 0.

**D7. Fixed threshold at 128** for all datasets (half of the value range), not a dataset-specific value such
as the 75 often used for MNIST.

**D8. Batch 256, learning rate 0.2** (the common 0.1 at batch 128, scaled), 100 / 60 / 30 epochs for
CIFAR-10 / Fashion-MNIST / MNIST.
