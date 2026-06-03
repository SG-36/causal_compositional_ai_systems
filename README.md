# Environment Setup

This project requires Python 3.10+ with PyTorch, NumPy, Matplotlib, and PyYAML.

## Option 1: Using Conda (Recommended)

### Create the environment:
```bash
conda env create -f environment.yml
```

**Note:** The default environment uses CPU-only PyTorch. For GPU support with CUDA, you can install PyTorch with CUDA separately after creating the environment:
```bash
conda activate compositional_causal_learning
conda install pytorch pytorch-cuda=11.8 -c pytorch -c nvidia
```

### Activate the environment:
```bash
conda activate compositional_causal_learning
```

### Verify installation:
```bash
python -c "import torch; import numpy; import matplotlib; import yaml; print('All packages installed successfully!')"
```

## Option 2: Using pip

### Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Code

After activating your environment, you can run the experiments:

```bash
# Train models
python src/experiments/train_monolithic.py
python src/experiments/train_modular.py

# Run evaluations
python src/experiments/run_zero_shot.py
python src/experiments/run_few_shot.py --n_few_shot 100
```

