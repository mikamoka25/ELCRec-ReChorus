# Reproduction Environment

## Experimental environment

- Python 3.10.22
- PyTorch 2.4.1+cu124
- NVIDIA GeForce RTX 4060 Laptop GPU
- NumPy 1.26.4
- Pandas 2.2.3
- SciPy 1.14.1
- scikit-learn 1.5.2

## Installation

Run the following commands from the repository root:

    conda create -n elcrec-reproduction python=3.10.22 pip -y
    conda activate elcrec-reproduction
    python -m pip install torch==2.4.1+cu124 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install -r environments/requirements-rechorus.txt
    python -m pip check

The original root requirements.txt is retained from ReChorus.
It does not describe the environment used in this reproduction.

rechorus-win64-frozen.yml records the actual experimental environment.
It is Windows-specific and serves as a provenance record.

requirements-rechorus.txt records the frozen Python dependencies,
excluding PyTorch, which is installed separately.

Fresh-environment installation has not yet been independently validated.
