# Testbench for federated learning (FL) studies in healthcare settings

![Python version](https://img.shields.io/badge/Python-%E2%89%A53.13-blue) [![CI](https://github.com/riga/FLBench_/actions/workflows/ci.yml/badge.svg)](https://github.com/riga/FLBench/actions/workflows/ci.yml)

> [!NOTE]
> The code base grew out of a purely local training setup, and support for FL was added later.
> Some parts are therefore still being restructured.

## Scope

FLBench studies federated learning on a realistic medical task.

- **Data**: The [Camelyon17](https://camelyon17.grand-challenge.org) dataset (in its [WILDS](https://wilds.stanford.edu/datasets/#camelyon17) version) consists of 96×96 pixel patches of lymph node tissue, labeled as normal or tumor, from five hospitals that differ in staining and patch processing. Each hospital's patients are split into training, validation and test sets, so all evaluations are on unseen patients.
- **Local baselines**: A small CNN is trained on single hospitals and on the pooled data of all hospitals.
- **Federated learning**: Federated training with [Flower](https://flower.ai), with one client per hospital and the FedAvg, FedProx, FedAdam and SCAFFOLD strategies. Per-round histories track the global and local accuracies per hospital, client drift and the resulting accuracy gaps.
- **Privacy**: Clients can train with differential privacy (DP-SGD via [Opacus](https://opacus.ai), with a target $\varepsilon$ per hospital over all rounds). Client updates can be encrypted homomorphically (CKKS via [TenSEAL](https://github.com/OpenMined/TenSEAL)), so the server only ever aggregates encrypted weights.
- **Containers**: A rudimentary Docker Compose setup runs a SuperLink and one SuperNode per hospital, each with access only to its own data and its own isolated network, as a basis for simulating network conditions and compute limitations.

## Notebooks with summaries of data and results

- [eda.ipynb](./notebooks/eda.ipynb): Data exploration
- [results.ipynb](./notebooks/results.ipynb): Evaluation of results

## Project setup

Setup locally in an environment with Python 3.13 (or newer):

```bash
pip install -e .
pre-commit install

# for local pytorch with GPU support
pip install torch --index-url https://download.pytorch.org/whl/cu126

# source the environment setup script
source env.sh ""
```

The project relies on configurable paths for finding data, and storing model checkpoints, plots, etc.
Of particular importance are `FLB_CAMELYON_DIR` and `FLB_OUTPUT_DIR`, which can / should be set **before** the environment setup.
In any case, `env.sh` will choose sensible defaults and should be sourced before running commands.

## Example commands

Model checkpoints are saved in `$FLB_OUTPUT_DIR/models/cnn`, named after the main training parameters.

### Local training

Local trainings are used to develop the CNN, slightly optimize hyperparameters, and establish a baseline and upper bounds.

```bash
# baseline on the data of all hospitals
python -m flbench train cnn --seed 1

# baseline on the data of a single hospital
python -m flbench train cnn --hospitals 2 --seed 1
```

### Federated training

Federated trainings run as Flower apps (see `[tool.flwr.app.config]` in `pyproject.toml`).
They are started with `flwr run`, here in simulation mode with one SuperNode per hospital.

```bash
# FedAVG with the default settings
flwr run . --stream --federation-config "num-supernodes=5"

# other strategy and settings
flwr run . --stream --federation-config "num-supernodes=5" --run-config 'strategy="scaffold" seed=2'

# DP and CKKS encryption of client updates
flwr run . --stream --federation-config "num-supernodes=5" --run-config "dp-epsilon=8.0 ckks=true"
```

### Evaluation

Result plots and tables require that models were evaluated on test patients of their respective hospitals.
The following commands perform this evaluation and store resulting scores in `$FLB_OUTPUT_DIR/eval`.

```bash
# scores of models on their test patients
python -m flbench eval cnn "$FLB_OUTPUT_DIR/models/cnn/cnn__local__*.pt"

# scores on test patients of all hospitals
python -m flbench eval cnn --all-hospitals "$FLB_OUTPUT_DIR/models/cnn/cnn__local__*.pt"
```

### Results

The following commands are simple examples.
For all results and commands, see the [results.ipynb](./notebooks/results.ipynb) notebook.

```bash
# cross-hospital matrix of test accuracies
python -m flbench matrix "$FLB_OUTPUT_DIR/models/cnn/cnn__local__*.pt"

# accuracies, client drift and accuracy gaps per round, with local trainings as reference (-r)
python -m flbench history "$FLB_OUTPUT_DIR/models/cnn/cnn__fl__<run>.pt" -r "$FLB_OUTPUT_DIR/models/cnn/cnn__local__*.pt"
```
