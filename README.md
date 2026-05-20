# derimo

A sophisticated derivative pricing and modelling library built on rigorous stochastic calculus foundations.

## Installation

```bash
pip install derimo
```

## Overview

`derimo` provides pricing, modelling, and risk analysis across three asset classes:

- **Equity** — Black-Scholes, Heston, jump-diffusion
- **Rates** — Vasicek, CIR, Hull-White, LFM
- **Credit** — Intensity models, CDS pricing

## Usage

```python
from derimo.equity.models import BlackScholes
from derimo.rates.models import Vasicek
from derimo.credit.models import IntensityModel
```

## License

MIT
