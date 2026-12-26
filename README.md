# Hotel cancellations: does random testing flatter the model?

Code and data for a CPU5006 (Artificial Intelligence) Assessment S2 paper.

Two machine learning models, logistic regression and random forest, predict which hotel
bookings will be cancelled. The same bookings are scored under four testing methods, to see
how much of the usual score comes from copied rows and how much from knowing the season already.

## Run it

You need Python 3.12 or later.

On Windows: click Code, then Download ZIP. Right-click the ZIP and choose Extract All.
Open the extracted folder that contains `README.md`, click the address bar, type `cmd`
and press Enter. Then run these lines one at a time:

    py -m venv venv
    venv\Scripts\python -m pip install -r requirements.txt
    venv\Scripts\python describe.py
    venv\Scripts\python experiment.py
    venv\Scripts\python analyse.py
    venv\Scripts\python mechanism.py
    venv\Scripts\python open_bookings.py
    venv\Scripts\python figures.py

On Mac or Linux, use `python3 -m venv venv` and then `venv/bin/python` in place of
`venv\Scripts\python`.

`experiment.py` takes about an hour on two cores. It must finish before the four scripts
after it, because they read the score files it saves. `describe.py` works on its own.
The scripts write over the files in `results/` and `figures/`. All random choices use fixed seeds.

## Files

| File | What it does |
|---|---|
| `prepare.py` | loads and cleans the data, lists the predictors, finds copied rows |
| `models.py` | the two models and their preparation steps |
| `experiment.py` | tuning, the four testing methods and three extra runs |
| `analyse.py` | metrics and bootstrap intervals |
| `mechanism.py`, `open_bookings.py` | extra checks behind sections 4.2 and 4.3 of the paper |
| `figures.py` | figures 1 to 3 |
| `describe.py` | data facts quoted in the paper |
| `results/` | every number in the paper (the large `.pkl` score files are made when you run `experiment.py`) |
| `HOW_IT_WORKS.md` | plain-English guide |

## Data

`data/hotels.csv.gz` (compressed; pandas opens it directly) is the hotel booking demand data of Antonio, de Almeida and Nunes (2019),
*Data in Brief*, 22, pp. 41-49, https://doi.org/10.1016/j.dib.2018.11.126 (CC BY 4.0), in the
combined file published by the TidyTuesday project
(https://github.com/rfordatascience/tidytuesday, 11 February 2020).

## Use of AI tools

Claude (Anthropic, https://claude.ai) chose and planned the experiment, wrote all the code, found
the sources, drafted the paper's text and checked the results.
