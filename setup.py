#!/usr/bin/env python3

from setuptools import setup, find_packages

setup(
    name="HAPIES_v4",
    version="4.0.0",
    description="Hardware-Aware Pruning and Inference Optimization System",
    author="KiboTheNeko",
    url="https://github.com/KiboTheNeko/HAPEIES-optimizers",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "PyYAML>=6.0",
        "matplotlib>=3.7.0",
        "scikit-learn>=1.3.0",
        "tqdm>=4.65.0",
        "psutil>=5.9.0",
    ],
    extras_require={
        "dev": ["pytest", "black", "flake8"],
        "notebooks": ["jupyter", "ipython"],
        "mlflow": ["mlflow>=2.0.0"],
    },
    entry_points={
        "console_scripts": [
            "hapiestrain=src.core.trainer:main",
        ],
    },
)

