# Explicit upper bounds on the threshold of one-dimensional long-range percolation

Codes and data for the paper

> Guy Amit, *Explicit upper bounds on the threshold of one-dimensional long-range percolation*,
> [arXiv:2610.11872](https://arxiv.org/abs/2610.11872).

In the model, two sites at distance $r$ are connected with probability $p_r=C/r^{1+\sigma}$, with $0<\sigma<1$. The codes
evaluate upper bounds on the critical amplitude $C_c(\sigma)$ and plot them (figure 1 of the paper).

## Files

| File | Description |
|---|---|
| `bounds_data.py` | Evaluates the upper bounds on a grid of $\sigma$ and writes the two data files below. |
| `bounds_corollary.txt` | The bound $C^U(\sigma)$ of corollary 4 (single sites). Columns: $\sigma$, $C^U$, the minimizing $\alpha$, the closed form $C^{\rm cf}$, its minimizing $\alpha$. |
| `bounds_blocks.txt` | The bound of theorem 5 (blocks of $L$ sites). Columns: $\sigma$, the bound, $L$, $\alpha$. A value of 1 means that no bound below 1 was found for the block sizes tried. |
| `fig_bounds_jpa.py` | Plots figure 1 from the two data files. The Monte Carlo thresholds in it are from table I of G. Gori *et al*, [Phys. Rev. E **96**, 012108 (2017)](https://doi.org/10.1103/PhysRevE.96.012108). |

**Numbering.** The comments in `bounds_data.py` and the headers of the data files use the numbering of an earlier note:
"Corollary 2" is corollary 4 of the paper, and "Theorem 3" is theorem 5.

## Usage

The codes need Python 3 with NumPy, SciPy and Matplotlib.

To plot figure 1 from the data files (the argument is the folder of the data):

```
python fig_bounds_jpa.py .
```

This writes `fig_bounds_jpa.pdf` and `fig_bounds_jpa.png`.

To compute the data again (this overwrites `bounds_corollary.txt` and `bounds_blocks.txt`; it uses 6 processes):

```
python bounds_data.py
```

## Accuracy

Every series over $r$ is summed up to $r=2\times10^5$ and the rest is bounded from above, so every value in the data files is
an upper bound on the threshold, up to rounding. See section 6 of the paper. The value for $\sigma=0.9$ in table 1 of the
paper is the bound of corollary 6 and is not computed by these codes.
