# Skill or Luck Lab

A short, ungraded Streamlit simulation for FIN 4200, Week 5 (multifactor models and market efficiency). It supports the
Berk and van Binsbergen reading and the Research Affiliates case: students watch 1,000 simulated funds, give a few of them
real skill, and see how hard it is to tell skill from luck.

**The idea:** a fund's estimated alpha is noisy. With a realistic amount of firm-specific risk, a skilled fund needs decades of
data to stand out, while a few percent of zero-skill funds look skilled at any horizon. More data points are not more evidence;
more years are.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push this folder to GitHub, then on Streamlit Community Cloud choose the repo, branch `main` and main file `app.py`.

## Tests
```
pip install pytest
pytest
```

## Files
* `app.py` is the Streamlit interface.
* `skill.py` holds the pure functions (simulation, alpha estimate, standard error, years to detect), with no Streamlit.
* `tests/` holds tests for the math and for the app (Streamlit `AppTest`).

## The model
1,000 funds, monthly returns, up to 40 years. Every fund has beta = 1 to one shared market path (8% expected return, 16% volatility).
Fund return = market return + alpha/12 + a firm-specific shock with standard deviation `TE / sqrt(12)`, drawn separately for each fund.
Zero-skill funds have alpha = 0. Skilled funds have `alpha = IR x TE`, where IR is the information ratio (alpha per unit of
firm-specific risk, as in the course's discussion of the maximum Sharpe ratio). Alpha and TE are linked, so the app sets IR and TE, and alpha follows. Defaults: IR 0.3,
TE 7%, alpha 2.1%, 10 years, 1 skilled fund. These are teaching values, not estimates of real funds.

Students see only returns. The estimated alpha is the average monthly return in excess of the market, times 12. Its standard error is
`TE / sqrt(years)`; the t-statistic is the estimate divided by its standard error.

* Expected years until a skilled fund has t = 2: `(2 / IR)^2`, which does not depend on TE (44 years at IR 0.3, so even the 40-year slider does not quite reach it).
* Chance a skilled fund has t > 2 after T years: `1 - Phi(2 - IR sqrt(T))` (at IR 0.3: about 15% at 10 years, 26% at 20, 36% at 30, 46% at 40).
* About 2.3% of zero-skill funds have t > 2 at any horizon (about 23 of 999).
* Sampling monthly instead of annually does not add power; only years do.

The shocks are drawn once per market code, so moving a slider changes skill, risk or horizon without re-rolling the luck.
