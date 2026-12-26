# How it works, in plain English

**The idea.** A hotel wants to know which bookings will be cancelled. We train two models on old
bookings. The real question is whether the usual way of testing them is fair.

**Copies.** Four in ten bookings have a twin: another row with the same 21 details. If one twin is
in training and the other is in the test, the model has already seen the answer.

**The four tests.** Every test scores the *same* bookings (one quarter of a year at a time).

1. *Random*: the model learns from past bookings and from other bookings in the same quarter.
2. *Copies blocked*: as above, but twins are kept together, so no test booking has a twin in training.
3. *Days blocked*: as above, but nothing arriving on a test day is in training.
4. *Forward*: the model learns only from earlier arrivals. This is real life.

The training size is always the same. So if the score falls from one test to the next, the reason
is the kind of booking we took away.

**The two models.**
- *Logistic regression* gives each detail a weight, adds them up and turns the total into a chance
  between 0 and 1. It cannot remember single bookings.
- *Random forest* asks yes/no questions in 200 different decision trees and averages the answers. It
  finds combinations, but it can also memorise.

**The scores.**
- *ROC-AUC*: pick one cancelled and one kept booking at random. How often does the model give the
  cancelled one the higher chance? 0.5 is guessing, 1.0 is perfect.
- *Brier score*: how far the predicted chances are from what happened. Lower is better.
- *95% interval*: the range we get when we redraw the arrival days 1,000 times.

**Why some columns are left out.** The data were saved the day before arrival, so some columns were
filled in or changed after the booking was made. Using them would be peeking.

## What we found

- The usual random test makes random forest look 0.054 better (in ROC-AUC) than it is on future
  bookings. Logistic regression is only 0.014 too high.
- About 59% of the forest's extra score comes from twins, 14% from other bookings on the same day
  and 27% from having already seen part of that season.
- Random forest seems to beat logistic regression by 0.053. On future bookings it wins by 0.012.
- Adding up the chances for bookings that are still open gives more than twice the real number of
  cancellations. A booking that has lasted this long is safer than the model thinks.

## Questions a lecturer might ask

**Why not just delete the copies?** Nobody can tell whether they are mistakes or several rooms in one
group booking. Deleting them also removes many cancellations, which changes the problem.

**Why ROC-AUC and not accuracy?** The share of cancellations changes from quarter to quarter, and
accuracy moves with it. ROC-AUC does not.

**Why these two models?** One is simple and cannot memorise rows. The other is flexible and can. That
difference is what the experiment tests.

**What does "at least five bookings per leaf" do?** It stops a tree from making a rule for a single
booking. With no such limit the forest scored higher in the random test and lower on future bookings.

**Did you write the algorithms?** No. They come from scikit-learn. The experiment around them (the
four tests, the same-size training sets and the checks) is the original part.
