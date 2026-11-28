# HORIZON-MCF

Dynamic multi-agent resource allocation for **Perceptron Hackathon 2026** (Theme 4, Problem 7).

## Overview

| Stage | Scope | Status |
|-------|-------|--------|
| 1 | Online demand forecasting (RLS forecasters, trust gate, ACI buffer) | MVP |
| 2 | Min-cost-flow (MCF) dispatcher over zones | MVP |
| 3 | PPO-based learned allocation | Gated stretch (only if Stages 1–2 are solid) |

Supporting pieces: a PettingZoo multi-agent simulator, demand scenarios, and rule-based baselines for comparison.

## Build Status

**Code implementation starting (Task 0 initialized).**

## Local Setup

Requires Python 3.10–3.12.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest
```

If script execution is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

## Docs

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for the status ledger and module ownership.
