# Insuring Automation Risk: Reskilling Incentives, Correlated Displacement, and the Price of Aggregate Cover

Code and results for

> Aslan, I. (2026). Insuring automation risk: Reskilling incentives, correlated displacement, and the price of aggregate cover. Working paper, November 2026. [Abstract and PDF](https://ilkeraslan.github.io/papers/insuring-automation-risk.html)

![Figure 4 of the paper: cumulative return on the exposure-sorted portfolio, value and equal weighted](figures/fig_amh.png)

Automation of an occupation is a common shock to everyone in it, while the ability to move into other work depends on reskilling that an insurer cannot observe. The paper derives the optimal contract when the common shock is priced by outside capital: an index payment to every member of the occupation and a partial indemnity for those who fail to transition. The price of the automation state is estimated from CRSP portfolios sorted on workforce exposure to generative AI.

## Main results

| | Estimate |
|---|---|
| Price of the automation state for a holder of the market | 0.97 to 0.99, statistically indistinguishable from one |
| Price of the automation state for a holder of the most exposed firms | 0.86 to 0.91 |

## Files

| Path | Content |
|---|---|
| `code/model.py` | The contract problem: first best, second best, private hedging |
| `code/figs_lib.py` | Solver routines used by `figs.py` |
| `code/figs.py` | Tables 1 and 2 (`results.json`) and Figures 1 to 3 |
| `code/ext.py` | Selection extension and sensitivity (`sens.json`) |
| `code/fig_amh.py` | Figure 4, from `crsp/crsp_output.json` |
| `crsp/run_crsp.py` | Value-weighted exposure-sorted portfolios on CRSP and the price of automation states; writes `crsp_output.json` and `crsp_weekly_portfolios.csv` |
| `crsp/run_crsp2.py` | Longest available sample, core and supplemental exposure sorts, three-factor regression, dated model releases (Table 5); writes `crsp2_output.json` |
| `crsp/crsp_weekly_portfolios.csv` | Weekly returns of the five exposure portfolios (value- and equal-weighted, number of firms), sample market return, market return and risk-free rate |
| `figures/` | The figures of the paper |

## Running the code

```
python -m pip install -r requirements.txt
cd code
python figs.py
python ext.py
python fig_amh.py
```

These three scripts need no data beyond the files in this repository, take about fifteen seconds and reproduce `results.json`, `sens.json` and the figures.

The two scripts in `crsp/` need a WRDS account with CRSP and the CRSP/Compustat Merged link table, and two input files that are not redistributed here:

- `crsp/firmscores.csv`: the firm-level generative AI exposure scores of Eisfeldt, Schubert, Taska and Zhang, with columns `gvkey`, `firmgenaiexp_estz_total`, `firmgenaiexp_estz_core` and `firmgenaiexp_estz_supplemental`, available from the authors' data page.
- `crsp/gvkey_ticker_fallback.csv`: only read when the CRSP/Compustat link table is not available.

```
export WRDS_USER=<your WRDS user name>
cd crsp
python run_crsp.py
python run_crsp2.py
```

Their outputs, as used in the paper, are included.

## Data

CRSP daily stock file and CRSP/Compustat Merged, through Wharton Research Data Services; Fama–French factors from Kenneth French's data library; exposure scores from Eisfeldt, A. L., Schubert, G., Taska, B. and Zhang, M. B. (2023), "Generative AI and firm values", NBER Working Paper 31222. Firm-level CRSP and Compustat data are licensed and are not included; the repository holds portfolio-level results only.

## Citation

Please cite the paper. GitHub's "Cite this repository" button gives the reference in APA and BibTeX formats.

## Licence

Code: MIT licence (see `LICENSE`).

## Author

Ilker Aslan, Lecturer, Kalaidos University of Applied Sciences, Zürich
[ORCID 0000-0001-9241-9420](https://orcid.org/0000-0001-9241-9420) · [ilkeraslan.github.io](https://ilkeraslan.github.io)
