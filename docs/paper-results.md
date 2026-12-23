# HAPIES paper: method and results

This page summarizes the accompanying HAPIES paper. The figures and measurements come from the paper.

## Joint channel alignment

The output of convolutional layer `l` is the input to layer `l + 1`. Let `w_out` be layer `l`'s output-channel processing step and `w_in` be the following layer's input-channel processing step. In the paper's block execution model, widths between hardware boundaries can leave allocated capacity idle. To align both layers, HAPIES maps the importance-ranked target channel count to a multiple of:

```text
joint_step = LCM(w_out, w_in)
```

- **Clipping** chooses the smallest aligned width at or above the target.
- **Stacking** chooses the largest aligned width at or below the target.
- **Rounding** uses Clipping if the target's remainder is at least `0.33 × joint_step`; otherwise it uses Stacking.

The paper discusses L1-norm, LAMP, and HRank for filter ranking. For post-pruning recovery, it uses the unpruned model as a teacher, with distillation temperature `4.0`, loss weight `0.7`, and five fine-tuning epochs with AdamW at a learning rate of `0.001`.

## Hardware profiles

Table I lists the following channel-processing steps. The paper estimates these boundaries by sweeping convolution widths and looking for jumps in measured latency.

| Platform | Output step | Input step | Joint step |
| --- | ---: | ---: | ---: |
| NVIDIA Jetson Nano 4GB | 8 | 32 | 32 |
| NVIDIA Jetson Orin Nano | 16 | 64 | 64 |
| NVIDIA Jetson Xavier NX | 64 | 32 | 64 |
| Raspberry Pi 5 8GB | 16 | 4 | 16 |
| Orange Pi 5 16GB | 32 | 8 | 32 |

These are the paper's profiles. The repository's example configurations are in [`configs/hardware_profiles.yaml`](../configs/hardware_profiles.yaml).

## Accuracy and latency at 60% sparsity

Table II reports the following measurements for ResNet-56 on CIFAR-10. The paper lists the same top-1 accuracy for each method on both devices, so accuracy is shown once here.

| Method | Top-1 accuracy | Jetson Nano 4GB latency | Raspberry Pi 5 latency |
| --- | ---: | ---: | ---: |
| HAPIES Rounding | 88.30% | 5.84 ms | 25.48 ms |
| HAPIES Stacking | 85.10% | 5.54 ms | 24.79 ms |
| HAPIES Clipping | 89.60% | 5.86 ms | 25.82 ms |
| LAMP | 87.10% | 6.28 ms | 27.30 ms |
| HRank | 86.50% | 5.98 ms | 25.88 ms |
| Magnitude-L1 | 84.20% | 6.26 ms | 25.49 ms |
| Magnitude-L2 | 84.60% | 5.94 ms | 25.84 ms |

The Jetson Nano scatter plot is [Figure 1](figures/accuracy-latency-jetson-nano.png). The broader latency comparison in [Figure 2](figures/cross-platform-latency.png) shows Jetson Nano, Orin, Raspberry Pi 5, Orange Pi, and LattePanda. The paper's experimental setup names CIFAR-10, SVHN, and Fashion-MNIST; the table above is specific to CIFAR-10.

## Scope

The paper focuses on convolutional networks. Its hardware profiles assume a static workload; changing the batch size or sharing a device with concurrent workloads can shift the effective processing boundaries. The paper also reports diminishing accuracy recovery from distillation beyond roughly 75% sparsity.
