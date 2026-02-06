# HAPIES v4

Hardware-Aware Pruning and Inference Optimization System (HAPIES) v4

## Overview

HAPIES v4 is a comprehensive framework for hardware-aware model optimization, featuring pruning, hardware profiling, and performance evaluation.

## Project Structure

```
HAPIES_v4/
├── src/
│   ├── core/
│   │   ├── hardware_profiles.py  # Hardware specifications
│   │   ├── pruners.py            # Model pruning algorithms
│   │   ├── models.py             # Model definitions
│   │   └── evaluators.py         # Performance evaluation
│   ├── benchmarks/
│   │   ├── benchmark_runner.py   # Benchmark execution
│   │   └── dataset_manager.py    # Dataset handling
│   └── utils/
│       ├── visualization.py     # Plotting utilities
│       └── metrics.py            # Performance metrics
├── notebooks/
│   ├── 01_baseline_training.ipynb
│   ├── 02_pruning_comparison.ipynb
│   └── 03_hardware_simulation.ipynb
├── configs/
│   ├── hardware_profiles.yaml
│   └── experiment_configs.yaml
├── data/
├── models/
├── results/
├── requirements.txt
└── setup.py
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Usage

See the notebooks directory for comprehensive examples.

## License

MIT License

