# run-or-pass-cfb

Can you tell whether a college football offense is going to run or pass before the snap? That's what we tried to figure out for our CSCI 4521 (Intro to ML) final project at the University of Minnesota, Fall 2026.

Samrita Khurana, Alyssa Bai, Samved Mamillapalli

## What we did

We pulled every FBS play from 2022 to 2025 from the CollegeFootballData API (about 614k plays), threw out kicks, kneels, spikes, penalties and a few other things, and ended up with about 415k run/pass plays. Sacks count as passes and QB scrambles count as runs.

Each play has 8 features: down, distance, yards to goal, quarter, seconds left in the quarter, score difference, and both teams' timeouts. We also tried adding 4 features about the previous play on the drive (was it a pass, how many yards it gained, plays so far, first play of the drive or not).

We trained on 2022-23, tuned on 2024, and only touched 2025 at the very end for testing. Splitting by season felt more honest than a random split, since that's how you'd actually use something like this.

Models:
- a few baselines: always guess run, a simple down & distance rule, and logistic regression
- an MLP in PyTorch (12 -> 64 -> 32 -> 1), grid searched over layer sizes, learning rate and batch size
- QDA and LDA written from scratch in NumPy, with a regularization term on the covariance that we tuned on 2024

## Results (2025 season, 100,530 plays)

| Model | Accuracy | AUC |
|---|---|---|
| Always run | 50.9% | - |
| Down & distance rule | 55.4% | - |
| Logistic regression | 61.3% | 0.657 |
| LDA | 61.2% | 0.656 |
| QDA | 61.8% | 0.659 |
| MLP | 65.2% | 0.719 |
| MLP + previous play | 65.9% | 0.724 |

The MLP beat everything else by about 4 points. The linear and Gaussian models all got stuck around 61-62%, which makes sense, since play calling depends on combinations of features (3rd and short vs. 3rd and long, etc.) that one Gaussian per class doesn't really capture. The previous play only helped a little.

We also looked at Minnesota since we're here. The Gophers went from passing 35% of the time in 2022 to about 54% in 2024-25. The MLP gets them right 64.9% of the time vs. a 66.0% Big Ten average, so they're only slightly harder to read than everyone else. The simpler models had a harder time with them, though.

For context, NFL papers get 72-80%, but they usually have team and personnel info, which we didn't.

## Running it

You'll need a free API key from collegefootballdata.com. The notebook was written in Colab and reads the key from a Colab secret called CFBD_API_KEY, so add that first and then run everything top to bottom.

pip install -r requirements.txt

Pulling all four seasons from the API takes a while.

## Files

- run_or_pass.ipynb: the full notebook (data, models, plots)
- run_or_pass.py: same code as a script
- poster.pdf: our class poster
- figures/: plots from the poster
