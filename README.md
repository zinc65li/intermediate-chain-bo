# Intermediate-chain Bayesian optimization

Use intermediate measurements (e.g. emulsion particle size, molecular
weight, Tg, DMA modulus features) to optimize final performance
(e.g. dirt pickup resistance, scratch resistance) with fewer expensive
final tests.

This is a two-stage simplification of grey-box Bayesian optimization /
Bayesian optimization of function networks (Astudillo & Frazier, 2021):

    inputs --(stage-1 GPs)--> intermediates --(stage-2 GP)--> final
    inputs -------------------(direct path, kept)----------> final

- Stage 1: one GP per intermediate, trained on every record that
  measured it, including historical records with no final performance.
- Stage 2: GP from (intermediates, inputs) to final performance,
  trained on paired records only. The direct input path is kept.
- Selection: expected improvement with intermediates integrated out,
  estimated by Monte Carlo propagation. Candidates are chosen only in
  the original input space; intermediates are predicted, never set.

Relationships between intermediates and final performance do not need
to be known in advance; stage 2 learns them from paired data.
Intermediates are standardized internally before entering stage 2, so
their units do not matter (molecular weight ~1e5 next to Tg ~1e2 is
fine); a regression test checks that rescaling intermediates does not
change the suggested candidate.

## Usage

```python
import torch
from chain_bo import ChainBO, Dataset

bo = ChainBO(target_params, bounds,
             intermediates=["particle_size", "modulus"])
cand, info = bo.suggest(target, "scratch", sources=[hist], q=2)
```

`Dataset(name, param_names, X, Y)`: X is (n, d) raw parameter values,
Y maps metric names to (n,) tensors with NaN where not measured.

## Preconditions (check before trusting it)

1. Measured intermediates actually carry much of the inputs' effect on
   final performance.
2. Enough paired records (intermediates + final both measured) to
   learn stage 2; rule of thumb >= 8. This is the limiting requirement.
3. Intermediate records are more numerous / cheaper than final tests.
4. Curve measurements (e.g. DMA) are first reduced to a few features
   (Tg, modulus at relevant temperatures, loss peak). That reduction
   is a domain decision.

## Evidence and limits

Synthetic check (`benchmark/run_chain.py`): 4 inputs, 2 intermediates,
8 paired + 60 intermediate-only records, 12 rounds, 4 repeats: chain
mean best 0.631 vs direct GP 0.609 (optimum ~0.644) -- roughly the
same level in ~4 rounds that direct modeling reached in 12. The
synthetic stage-2 relationship was clean; real-data gain will be
smaller and must be validated by backtesting on historical data
(hide final labels, simulate the optimization loop).

Known simplification: intermediates are modeled independently, so
correlations among them are not captured when sampling. A multi-output
stage-1 model is the next step if intermediates are strongly correlated.

Requires: torch, botorch, gpytorch. Self-contained single module.
Run tests: `python test_chain_bo.py`
