| model | target | tuning | rmsle | median_ape | max_ape | rmse_usd |
|---|---|---|---|---|---|---|
| linear | raw | default | 5.156 | 202.1% | 5471% | 919,280 |
| linear | log | default | 0.113 | 4.3% | 38% | 268,165 |
| svr_unscaled | raw | default | 1.879 | 94.0% | 1371% | 1,251,825 |
| svr | raw | default | 0.898 | 40.0% | 1548% | 731,234 |
| svr | raw | nested | 2.842 | 25.5% | 238% | 628,090 |
| svr | log | default | 0.401 | 7.4% | 82% | 853,287 |
| svr | log | nested | 0.223 | 3.7% | 49% | 604,414 |
| dt | raw | default | 0.528 | 38.0% | 122% | 908,397 |
| dt | raw | nested | 0.528 | 38.0% | 122% | 908,397 |
| dt | log | default | 0.528 | 38.0% | 122% | 908,397 |
| dt | log | nested | 0.546 | 38.0% | 122% | 908,416 |
| rf | raw | default | 0.416 | 14.9% | 117% | 805,105 |
| rf | raw | nested | 0.416 | 14.9% | 117% | 805,105 |
| rf | log | default | 0.432 | 25.2% | 97% | 775,346 |
| rf | log | nested | 0.432 | 25.2% | 97% | 775,346 |
