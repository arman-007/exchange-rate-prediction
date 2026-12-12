# Multivariate experiment (set aside)

`multivariate_forecasting.ipynb` is the thesis's multivariate experiment (Table 4.2), as run in Colab in 2023.
It adds ten monthly macroeconomic indicators to the daily exchange rate.

It has **not been re-checked yet**, and its saved outputs do not match Table 4.2 of the thesis. For example,
Bayesian ridge shows RMSE 11.90 here, against 1.556 in the thesis. Treat the numbers in this notebook as
unverified until it is reproduced like the univariate study in the repository root.

Something the re-run will have to handle: the indicators are monthly values copied to every trading day of
their month. Monthly figures are published weeks after the month ends, so a model using them on day *t*
sees data that was not yet available on day *t*. A fair test has to lag each indicator to its release date.
