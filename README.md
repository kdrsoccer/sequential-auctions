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
