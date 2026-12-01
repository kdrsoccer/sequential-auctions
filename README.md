# Sequential Second-Price Auctions with Long-Lived Buyers and a Short-Lived Fringe

Kyle D. Rothwell

Paper source, figure code, and a script that recomputes every reported number.

## Files

| File | What it is |
|---|---|
| `rothwell_sequential_auctions.tex` / `.pdf` | The paper |
| `make_figure.py` | Generates `fig_band.pdf` (Figure 1) |
| `fig_band.pdf` | Figure 1 |
| `check_numbers.py` | Recomputes Tables 1-3, the appendix examples, the Proposition 7 approximations, the simulation figures and the T_2 slopes, and compares them with the values in the paper |

## Reproduce

```bash
python3 -m pip install numpy scipy matplotlib
python3 check_numbers.py     # prints PASS/FAIL per item, about 15 seconds
python3 make_figure.py       # writes fig_band.pdf
pdflatex rothwell_sequential_auctions.tex && pdflatex rothwell_sequential_auctions.tex
```

`check_numbers.py` does not reproduce the best-response grid check described in Section 4.4.

## AI use

See the declaration at the end of the paper.

## Horizon recursion (Section 4.5)

- `horizon_solver.py` — solves the recursion (T^t_k, beta^t_k) of Theorem 3 for any horizon and number of long-lived buyers.
- `check_formula.py` — Lemma 5 formula against Table 2.
- `check_ranking_slope.py N` — ranking and slope bounds of Theorem 3 for parameter set N in {0,1,2}; prints four-auction bids. A few minutes each.
- `check_logF.py` — Lemma 3(ii) for a distribution that is not log-concave.
- `check_deviation4.py N` — best-response test of the four-auction equilibrium (K = 2) for parameter set N in {0,1,2}. About two minutes each.

`check_numbers.py` also recomputes the K = 3 and four-auction numbers of Sections 4.4-4.5, independently of `horizon_solver.py`.
