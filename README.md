# HAPIES: Hardware-Aware Pruning for Intelligent Edge Systems

Research code accompanying the published paper **“HAPIES: A Hardware-Aware Pruning Framework for Intelligent Edge Systems via Joint Constraint Optimization.”**

Reducing a neural network's FLOPs does not always make inference faster. An edge accelerator may still schedule the same number of channel-processing blocks after pruning. HAPIES addresses this latency gap by aligning a convolutional layer's retained channels to both its output-channel processing step and the next layer's input-channel processing step.

| Strategy | How it aligns the retained channel count | Goal |
| --- | --- | --- |
| **Clipping** | Round up to the next aligned width | Preserve accuracy |
| **Stacking** | Round down to the previous aligned width | Reduce latency |
| **Rounding** | Choose between the two using a block-occupancy threshold | Balance accuracy and latency |

## Results from the paper

![Scatter plot comparing top-1 accuracy and inference latency for five pruning methods on the Jetson Nano](docs/figures/accuracy-latency-jetson-nano.png)

*Figure 1. Accuracy–latency trade-off on CIFAR-10 and NVIDIA Jetson Nano 4GB.*

![Grouped bars comparing the inference latency of the three HAPIES strategies, LAMP, and HRank across five edge devices](docs/figures/cross-platform-latency.png)

*Figure 2. Cross-platform inference latency at 60% sparsity.*

In the paper's ResNet-56/CIFAR-10 comparison at 60% sparsity on the Jetson Nano 4GB, **Rounding** reached **88.30%** top-1 accuracy at **5.84 ms**, compared with **87.10%** at **6.28 ms** for LAMP. **Stacking** had the lowest latency in that table (**5.54 ms**); **Clipping** had the highest accuracy (**89.60%**).

See [the method, hardware profiles, and complete accuracy/latency comparison from Table II](docs/paper-results.md).

## Run a local latency check

Clone the repository and run the commands from its root:

```bash
git clone https://github.com/KiboTheNeko/HAPEIES-optimizers.git
cd HAPEIES-optimizers
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Time an untrained ResNet-18 on the CPU with synthetic input. The check does not need a dataset or model checkpoint:

```bash
python - <<'PY'
import torch

from src.core.evaluators import LatencyEvaluator
from src.core.models import get_model

model = get_model("resnet18", pretrained=False)
evaluator = LatencyEvaluator(warmup_iterations=2, measurement_iterations=5)
with torch.no_grad():
    results = evaluator.evaluate(model, input_shape=(1, 3, 224, 224), device=torch.device("cpu"))
print(f"Mean CPU inference latency: {results['latency_mean_ms']:.2f} ms")
PY
```

The checkout contains research utilities. The full paper experiment pipeline, trained checkpoints, and raw edge-device measurements are needed to reproduce the paper figures and are not included.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/core/`](src/core/) | Model factories, pruning utilities, hardware profiles, and evaluators |
| [`src/benchmarks/`](src/benchmarks/) | Benchmark and dataset helpers |
| [`src/utils/`](src/utils/) | Metrics and plotting helpers |
| [`configs/`](configs/) | Example experiment and hardware configurations |
| [`notebooks/`](notebooks/) | Outlines for training, pruning comparisons, and hardware simulation |
| [`docs/`](docs/) | Paper method, figures, and reported results |

## Citation

Please cite the paper if you use this work:

> Shadid Al Akib, Fahim Hasan, Quafshad Tayush Nur, Dewan Muhammad Inamul Hoque, Twisha Titirsha, and Touhidur Rahman. “HAPIES: A Hardware-Aware Pruning Framework for Intelligent Edge Systems via Joint Constraint Optimization.”

Machine-readable citation metadata: [`CITATION.cff`](CITATION.cff).

## License

Repository code is licensed under the [MIT License](LICENSE). Figures 1 and 2 are reproduced from the paper cited above.
