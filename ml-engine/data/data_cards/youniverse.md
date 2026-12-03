# Data card: YouNiverse (public YouTube metadata)

- Source: Zenodo record 4650046 (https://zenodo.org/records/4650046), license CC BY 4.0
- Files used: yt_metadata_en.jsonl.gz (13.6 GB), df_channels_en.tsv.gz (6 MB)
- Not stored in git: download the files into ml-engine/data/raw/ to rebuild.
- Crawl: late 2019; view counts are a single snapshot from that crawl.

## Build and train

    python -m ml_engine.datasets.build_youniverse data/raw/yt_metadata_en.jsonl.gz \
        data/raw/df_channels_en.tsv.gz data/processed/youniverse_records_full.jsonl \
        --sample-rate 0.05 --max-channels 7000
    python -m ml_engine.training.train_youniverse data/processed/youniverse_records_full.jsonl \
        artifacts/registry reports/youniverse_training_full.md --version 0.3.0-youniverse

Run from ml-engine/ with the repo root on PYTHONPATH.

## Sample used

- 5% of channels chosen by a hash of the channel id, spread over the whole file
- Uploads 2014-01-01 to 2019-04-30 (videos need time to settle before the crawl)
- 665,774 videos from 5,929 channels; train 427,280 rows, test 238,494 rows

## Targets

- log2_view_ratio: log2(views / median views of the channel's previous 15 videos)
- beat_baseline: 1 if that ratio is above 0, else 0
- suitability uses beat_baseline as a proxy; its real target (average view %) is private YouTube Analytics data

## Limits

- Earlier-video view counts are as of the crawl, not as of each upload day.
- No watch time, retention curves, audio or visual features: quality, retention and clip models cannot be trained from this data.
