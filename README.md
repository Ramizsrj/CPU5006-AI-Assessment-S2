# Hotel cancellations: does random testing flatter the model?

Code and data for a CPU5006 (Artificial Intelligence) Assessment S2 paper.

Two machine learning models, logistic regression and random forest, predict which hotel
bookings will be cancelled. The same bookings are scored under four testing methods, to see
how much of the usual score comes from copied rows and how much from knowing the season already.

## Run it

    pip install -r requirements.txt
    python describe.py      # facts about the data
    python experiment.py    # trains the models (about an hour on two cores)
    python analyse.py       # tables, with 95% intervals
    python mechanism.py     # who gains from copies; expected against actual totals
    python open_bookings.py # totals for bookings still open when a window begins
    python figures.py       # the figures

Python 3.11 or later. All random choices use fixed seeds.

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

An AI assistant (Claude, Anthropic) helped to plan the experiment, write and comment this code
and check the results.
