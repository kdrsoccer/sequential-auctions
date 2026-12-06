# Sequential Second-Price Auctions with Long-Lived Buyers and a Short-Lived Fringe

Kyle D. Rothwell

Paper source, figure code, and scripts that recompute the reported numbers. Appendix G of the paper says what each script covers and which one reported computation no script reproduces.

## Files

| File | What it is |
|---|---|
| `rothwell_sequential_auctions.tex` / `.pdf` | The paper |
| `make_figure.py` | Generates `fig_band.pdf` (Figure 1) |
| `fig_band.pdf` | Figure 1 |
| `check_numbers.py` | Recomputes Tables 1, 3 and 6, the appendix examples, the Proposition 6 approximation, the simulation figures and the T_2 slopes, and compares them with the values in the paper |
| `check_revenue.py` | Recomputes the numbers of Section 6 (Revenue): the revenue identity, Table 5, the one-buyer closed form, the price paths, and Table 2 (size of the inefficiency on a grid of parameters) |
| `check_disclosure.py` | Recomputes the numbers of Section 5 (winning bid only): Table 4, the game with an uncertain number of rivals, the first bid under both disclosure rules, the simulation, and the best-response tests; first bids for three long-lived buyers |
| `check_disclosure_F.py` | The Section 5 comparison of first bids for a non-uniform distribution |
| `check_horizon_k2.py` | Four-auction illustration of the any-horizon theorem for two long-lived buyers with only the winning bid announced, with a simulation of the full equilibrium |
| `check_priceonly.py` | Price-only announcement, two long-lived buyers: gain from bidding above the price-setter in the candidate continuation equilibrium, and the closed-form counterexample (Section 5.7) |
| `check_lowtypes.py` | Position of the bid within the band for low types, three long-lived buyers (appendix on uniqueness) |
| `check_ordered.py` | Random test of the ordered-beliefs inequality and the kernel identity behind its proof (appendix on likelihood-ratio order) |
| `check_credibility.py` | Appendix F (commitment and announcing nothing), two long-lived buyers: the seller's gain from misreporting to trusting buyers (Table 7), the no-announcement equilibrium with best-response tests and a direct simulation test, and revenue and surplus under three rules (Table 8) |
| `check_beliefs.py` | Independent solver for the two-auction game with any belief and for the three-auction state with three buyers; tests the lemmas on beliefs and bounds in the appendices |

## Reproduce

```bash
python3 -m pip install numpy scipy matplotlib
python3 check_numbers.py     # prints PASS/FAIL per item, about a minute and a half
python3 check_revenue.py     # Sections 4.3 and 6, about six minutes
python3 check_disclosure.py all  # Section 5, about forty minutes on two cores
python3 check_disclosure_F.py    # Section 5, non-uniform values, about five minutes
python3 check_horizon_k2.py      # four auctions, two long-lived buyers, about fifteen minutes
python3 check_priceonly.py       # Section 5.7, about one minute
python3 check_lowtypes.py        # appendix on uniqueness, a few seconds
python3 check_ordered.py         # appendix on ordered beliefs, a few seconds
python3 check_beliefs.py         # appendices on beliefs and four auctions, about one minute
python3 check_credibility.py     # Appendix F, about five minutes on two cores
python3 make_figure.py       # writes fig_band.pdf
pdflatex rothwell_sequential_auctions.tex && pdflatex rothwell_sequential_auctions.tex
```

The best-response grid check described in Section 4.4 is reproduced by `check_deviation3.py`, listed below, and not by `check_numbers.py`.

## Horizon recursion (Section 4.5)

- `horizon_solver.py`: solves the recursion (T^t_k, beta^t_k) of Theorem 3 for any horizon and number of long-lived buyers.
- `check_formula.py`: Lemma 5 formula against Table 3.
- `check_ranking_slope.py N`: ranking and slope bounds of Theorem 3 for parameter set N in {0,1,2}; prints four-auction bids. A few minutes each.
- `check_logF.py`: Lemma 3(ii) for a distribution that is not log-concave.
- `check_deviation4.py N`: best-response test of the four-auction equilibrium (K = 2) for parameter set N in {0,1,2}. About two minutes each.
- `check_deviation3.py`: best-response test of the three-auction equilibrium (K = 2) described at the end of Section 4.4, for five parameter sets, and the rejection of the midpoint solution; fails if any gain exceeds 5e-5. About two minutes.
- `check_lip.py`: range of the inverse-bid ratio across bounds quoted in Section 4.4, for the same five parameter sets; fails if it leaves [0, 1]. About one minute.

`check_numbers.py` also recomputes the K = 3 and four-auction numbers of Sections 4.4-4.5, independently of `horizon_solver.py`.
