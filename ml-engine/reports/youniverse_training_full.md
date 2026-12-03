# Content Pilot M2 - training on YouNiverse

- Records: 665,774 videos from 5,929 channels (uploads 2014-01-10 to 2019-04-30)
- Split: train on earlier videos; test on later videos and on held-out channels
- A model is saved only if it passes the leakage checks and beats its starting weights

| Model | Target | Train rows | Test rows | Starting weights | Trained | Saved |
|---|---|---|---|---|---|---|
| performance_model | log2_view_ratio | 427,280 | 238,494 | MAE 1.359, Spearman 0.057 | MAE 1.354, Spearman 0.106 | no |
| demand_model | beat_baseline | 427,280 | 238,494 | MAE 0.499, AUC 0.498 | MAE 0.500, AUC 0.507 | no |
| suitability_model | beat_baseline | 427,280 | 238,494 | MAE 0.489, AUC 0.548 | MAE 0.481, AUC 0.609 | yes |

## Outcome

- **performance_model**: does not beat the prior (38s)
- **demand_model**: does not beat the prior (35s)
- **suitability_model**: ok (35s)
