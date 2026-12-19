# Pattern Recognition

[![Python](https://img.shields.io/badge/python-3.14%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-package%20manager-261230?logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![wakatime](https://wakatime.com/badge/user/80534b34-ed1e-4b71-9af1-e2de960ccc58/project/cf842eab-ae70-4648-ace3-89a2490b725c.svg)](https://wakatime.com/badge/user/80534b34-ed1e-4b71-9af1-e2de960ccc58/project/cf842eab-ae70-4648-ace3-89a2490b725c)

## Prerequisites

Before you begin, make sure you have `uv` installed. `uv` will automatically download and manage the correct Python version of this project.

### Installing `uv`

If you don't have `uv` installed, you can install it using the following methods:

Linux/MacOS:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Or via pip:
```bash
pip install uv
```

## Setup and Environment Configuration

1. **Clone the repository:**

```bash
git clone git@github.com:isenf/rec-pad.git
cd rec-pad
```

2. **Create the virtual environment and install dependencies:**

```bash
uv sync
```

3. **Activate the virtual environment (optional):**

For Linux/macOS:
```bash
source .venv/bin/activate
```

For Windows:
```cmd
.venv\Scripts\activate.bat
```

## Running the project

The CLI entry point is `src/rec_pad/main.py`. The `--task` flag accepts one or more stage names.

### Available tasks
- `eda`: exploratory data analysis, with correlation heatmaps (raw) + violin / pair / parallel-coords plots (post-selection).
- `proba`: probability analysis, with priors, events, unions, intersections, conditionals, class-conditional PDFs and posteriors.
- `clustering`: clustering, hierarchical (euclidean + correlation), k-means (and elbow method).
- `classification`: classification, evaluates all models on the full and the selected feature set.
- `all`: shorthand for `eda proba clustering classification`

Default when no `--task` is passed: `classification`.

### Examples

Run the full pipeline:
```bash
uv run src/rec_pad/main.py --task all
```

Run only exploratory data analysis:
```bash
uv run src/rec_pad/main.py --task eda
```

Run EDA and probability analysis in one shot:
```bash
uv run src/rec_pad/main.py --task eda proba
```

Run clustering and classification:
```bash
uv run src/rec_pad/main.py --task clustering classification
```

### CLI help

```bash
uv run src/rec_pad/main.py --help
```
Options available: all, eda, proba, clustering, classification
