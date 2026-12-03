# Data cards

Every dataset placed in `ml-engine/data/` gets a card here, named after the
file (`<dataset>.md`). Data files themselves are never committed.

## Template

```markdown
# <dataset name>

- **Source:** which M3 export or integration produced it, and retrieval window (UTC)
- **Terms:** the platform terms the collection relied on (see docs/data_sources_and_terms.md)
- **Rows / creators:** counts, and the date range of `published_at`
- **Fields:** feature names, units, and which M1 extractor version produced them
- **Targets:** which outcome fields exist (views, avg_view_pct, ctr, retention curves)
- **Known gaps:** languages (e.g. Hinglish transcripts), niches or regions under-represented
- **Personal data:** none expected; describe how creator identifiers are pseudonymised
- **Validation:** output of `ml_engine.datasets.validate.validate_records(...).summary()`
```
