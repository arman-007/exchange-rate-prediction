# Data

The scripts expect `data/data1.1.csv`: 1,012 trading days, 1 Jan 2019 to 30 Dec 2022. The file is not
included in this repository yet; its source is being checked (see below).

| Column | Meaning | Frequency | Source (thesis §3.2) |
|---|---|---|---|
| `Date` | trading day (weekends and public holidays excluded) | daily | |
| `Price` | USD-BDT exchange rate, BDT per USD | daily | investing.com |
| `BDInflationRate` | Bangladesh inflation rate | monthly, copied to each day of the month | Bangladesh Bank |
| `USAGDPM`, `USAInflationRate`, `USAMoneySupplyM`, `USExports`, `USImports`, `USTradeBalance` | US macro indicators | monthly, copied to each day | US sources (Census.gov) |
| `UStradeingoodswithBangladesh{Exports,Imports,Balance}M` | US goods trade with Bangladesh | monthly, copied to each day | Census.gov |

The univariate study in the repository root uses only `Date` and `Price`.
