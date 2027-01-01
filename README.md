# AiSara

**One engine for many jobs, when you have little data. Every answer can be checked.**

AiSara learns from a table of known cases. It estimates numbers, answers yes/no questions, sorts text into categories and learns control tasks from its own trials. You do not have to tune it.

[Live demo at aisara.ai](https://aisara.ai)

![Three credit examples. Each receipt adds up to the risk score.](images/receipt_credit.png)

*A receipt for a credit example. The parts add up to the score, so you can see what raised it and what lowered it.*

## What it can do

| Job | Result |
|---|---|
| Numbers from small tables | Smallest error of seven methods on 10 of 13 tables with at most 200 training rows, all with default settings |
| Lower and upper limits | Asked for 95%; the limits contained 93% of the real results on 12 tables that were not used to design them |
| Text, from short descriptions and no labelled examples | 90.0% on news topics, 87.8% on bank requests |
| Simulated throwing robot | Learned in 10 tries; a neural network with reinforcement learning needed 50 |
| Simulated robot arm with broken joints | Reached its target again after a median of 5 tries |
| Simulated drilling (geosteering) | In its best setting, kept a median of 95% of the well inside the oil layer |

A method made for one task can be more accurate, and large tables tend to favour gradient boosting. The strength of AiSara is that one explainable engine does all of these jobs.

![Simulated geosteering: AiSara steers a well inside a layer.](images/geosteering.gif)

*Geosteering in a simulator. The geosteering code is not public. Access is through a commercial licence.*

## Why you can check it

AiSara is built on kriging, a method from the earth sciences. It estimates a new case from the known cases that are most similar to it. So for each answer it can show:

- which known cases stand behind the estimate, and how much each one counts;
- a receipt, with parts that add up to the score;
- a lower and an upper limit.

## Good for live work

Some data never stops arriving: the next metre of a well, the next try of a robot. With AiSara, each new result joins the known cases and the engine learns again, with nothing for you to tune. In our simulations it kept learning while a well was drilled, after the joints of a robot arm broke, and after a drone got a heavier load (the program was told when the load changed).

Adding one new row is quick, because the engine can keep its structure and only adjust to the new data (`EngineK(X, y, prev=model)`). In a test with three inputs this took about 5 ms with 20 rows and 55 ms with 200 rows. Learning everything from the start takes about a second for a small table and under a minute for most tables with up to 2,000 rows. A faster or noisier signal could be filtered first. We have not tested that, and we have not yet tried AiSara on a live system outside a simulator.

## Start

```
pip install numpy scipy
python example.py
```

```python
from krig import EngineK

model = EngineK(X, y)                              # a table of inputs, and the known results
estimate = model.predict(X_new)
estimate, low, high = model.limits(X_new, 0.95)    # with a lower and an upper limit
share = model.weights(X_new)                       # how much each known case counts
```

## Notebooks

| Notebook | What it shows |
|---|---|
| [AiSara-demo](AiSara-demo.ipynb) | Tables, the credit receipt, a simulated throwing robot, and a place for your own table |
| [AiSara-tasks](AiSara-tasks.ipynb) | Search for the best settings, simulated Pong, robot arm and drone |
| [AiSara-text-demo](AiSara-text-demo.ipynb) | Sorting text from your own descriptions (downloads a language model the first time) |

Each notebook contains all the code that it needs.

## Licence

AiSara is **source-available, not open source**. Copyright (c) 2026 DEEP WADI SDN. BHD.

- Non-commercial use: free, under PolyForm Noncommercial 1.0.0.
- Education: free, also at private universities and for paid courses.
- Companies of any size: a 90-day evaluation is free. After that, a paid licence is needed: zaim@aisara.ai
- Two more methods are not public: managing missing data, and rapid changes in data (in development). Access is through a commercial licence: zaim@aisara.ai

The full terms are in [LICENSE.md](LICENSE.md). The data tables in the notebooks belong to their owners and keep their own licences.

## Please note

Test AiSara on your own data before you use a result. Do not make a decision about a person from a score alone. The robot, drone, Pong and drilling results come from simulators, not from real machines or wells.

Questions and results are welcome: open an issue, or write to zaim@aisara.ai.
