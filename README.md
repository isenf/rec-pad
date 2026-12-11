# Pattern Recognition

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

The CLI entry point is `src/rec_pad/main.py`. The `--task` flag accepts one or more stages names.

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
uv run src/rec_pad/main.py --task cluster classification
```

### CLI help

```bash
uv run src/rec_pad/main.py --help
```
Options available: all, eda, proba, clustering, classification
