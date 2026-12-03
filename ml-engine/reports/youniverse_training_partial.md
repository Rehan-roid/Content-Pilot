# Content Pilot M2 - training on YouNiverse

- Records: 302,903 videos from 2,675 channels (uploads 2014-01-13 to 2019-04-30)
- Split: train on earlier videos; test on later videos and on held-out channels
- A model is saved only if it passes the leakage checks and beats its starting weights

| Model | Target | Train rows | Test rows | Starting weights | Trained | Saved |
|---|---|---|---|---|---|---|
| performance_model | log2_view_ratio | 195,947 | 106,956 | MAE 1.355, Spearman 0.059 | MAE 1.352, Spearman 0.109 | no |
| demand_model | beat_baseline | 195,947 | 106,956 | MAE 0.499, AUC 0.494 | MAE 0.500, AUC 0.509 | no |
| suitability_model | beat_baseline | 195,947 | 106,956 | MAE 0.490, AUC 0.548 | MAE 0.481, AUC 0.610 | yes |

## Outcome

- **performance_model**: does not beat the prior (20s)
- **demand_model**: does not beat the prior (17s)
- **suitability_model**: ok (22s)
