# Dataset reconstruction

This directory provides exact cohort membership and split assignments for Weibo-17 and the image-recovered Weibo-21 cohort. Obtain the text and images from the original releases. The accompanying TSVs store post IDs and relative image references. A blank image field in the Weibo-17 inventory records an originally missing image.

Run the commands from the repository root. Supply trusted copies of the original releases.

## Weibo-17

Get the Weibo data from the [EANN release](https://github.com/yaqingwang/EANN-KDD18). Place `tweets/`, `rumor_images/`, `nonrumor_images/` and the three `*_id.pickle` files in `data/weibo/`.

```bash
PYTHONPATH='COOLANT++' python -m tools.prepare_weibo --root data/weibo \
  --keep-missing-image --event-pickles data/weibo/train_id.pickle \
  data/weibo/validate_id.pickle data/weibo/test_id.pickle
python data/apply_splits.py weibo-17 data/weibo/manifest.jsonl
```

The reference manifest contains 7,531 training-pool records and 1,996 test records.

## Weibo-21

Get the `train.pkl`, `val.pkl` and `test.pkl` files from the [MDFEND release](https://github.com/kennqiang/MDFEND-Weibo21) and put them in `data/sources/mdfend/`. Download the archive linked from [MCFEND](https://github.com/Nicozwy/MCFEND_WWW) and extract its `mcfend/news.csv` to `data/sources/mcfend/news.csv`.

```bash
PYTHONPATH='COOLANT++' python -m tools.prepare_weibo21 \
  --mcfend data/sources/mcfend/news.csv --mdfend data/sources/mdfend \
  --root data/weibo21 --workers 8
python data/apply_splits.py weibo-21 data/weibo21/manifest.jsonl
```

The preparer joins the original MDFEND splits to the Weibo records in MCFEND by normalized text, checks label agreement, and selects the first decodable image among up to five candidates. It reuses images already present under `data/weibo21/images/`. The published cohort contains 4,810 training-pool records and 1,158 test records. If an image URL has expired or now resolves to a different asset, recover the archived image used for that ID before claiming an exact rerun. The archived reference path identifies the retained candidate. Matching the path alone cannot verify the pixel contents.

## Exact splits

`apply_splits.py` checks the cohort's IDs, labels, original train/test membership and recorded image references, and writes `manifest_echo.jsonl` next to the prepared manifest. It sets each pool record's validation group from the archive. The three `holdout_0` through `holdout_2` columns give exact fitting and validation assignments. The training scripts reconstruct those assignments using the saved group IDs and seed. The [supplement](../ANECHO-Reproducibility-Supplement.pdf) explains how to read the split and echo-subset fields.

## Exploratory Twitter comparison

Obtain the post TSVs and image archives from the [MediaEval Verifying Multimedia Use release](https://github.com/MKLab-ITI/image-verification-corpus). Preserve the 2015 and 2016 directory layout below `data/twitter/`. Extract the 2015 dev and test image archives into their respective folders and the 2016 test images into `mediaeval2016/testset/`. Use the 2015 text files as image-ID aliases.

```bash
PYTHONPATH='COOLANT++' python -m tools.prepare_twitter --root data/twitter \
  --train-posts mediaeval2016/devset/posts.txt \
  --test-posts mediaeval2016/testset/posts_groundtruth.txt \
  --image-dirs mediaeval2015/devset mediaeval2015/testset mediaeval2016/testset \
  --alias-posts mediaeval2015/devset/tweets.txt mediaeval2015/testset/tweets.txt \
  --out data/twitter/manifest_2016.jsonl
python runs/reproduce.py twitter-2016 all
```

The archived Twitter run used 13,763 training-pool posts and 1,117 test posts. Compare these counts after reconstruction.
