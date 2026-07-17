# Energy Consumption Regression From Scratch

Regression project that implements simple and multiple linear regression with gradient descent from scratch on an energy-consumption dataset.

## Overview

The project compares several feature combinations for predicting energy consumption. It scans learning rates and epoch counts, reports mean squared error, and saves experiment plots.

## Tech Stack

- Python
- NumPy
- pandas
- Matplotlib
- Gradient descent
- Simple and multiple linear regression

## Dataset

The dataset is included at:

```text
data/assignment1dataset.csv
```

Expected columns include:

- `Square Footage`
- `Number of Occupants`
- `Appliances Used`
- `Average Temperature`
- `Energy Consumption`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python src\assignment12022170819.py
```

Generated plots are saved to:

```text
outputs/
```

## GitHub Readiness

Status: useful data-science project after path cleanup.

Recommended before publishing:

- Add generated result plots or screenshots.
- Add a short results table to this README.
- Add tests for normalization and gradient-descent functions.
- Add a license if public.
