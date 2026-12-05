# Methodology

The research runs end to end, from raw Steam data to a scored model. Each step below links to the code that does it.

## 1. Scraping

The [scraper](../apps/scraper/README.md) walks the SteamSpy list of app IDs, pulls each game's store details and rating from the Steam `appdetails` API (US store, English), and downloads up to 5 store screenshots per game. Requests are rate-limited and raw responses are cached, so a run can stop and resume. A second pass later pulled up to 10 screenshots for adult games, to give the smallest class more examples.

## 2. Filtering and Quality Checks

A game stays in when it's a real, available game with a valid PEGI or ESRB rating, no explicit adult content, and at least 3 usable screenshots. Blank and broken images are dropped, near-duplicate screenshots within a game count once (pHash), and editions of the same game are merged. Each game also gets a developer group, so the same studio never ends up on both sides of a split. Details and counts are in the [dataset page](../dataset/README.md).

## 3. Annotation and Labels

The scraper doubles as an annotation tool. It shows a game's screenshots without the name, genre, or rating, and every screenshot gets tagged for violence, blood, gore, weapons, sexual content, substances, horror, gambling, discrimination, how realistic the people look, and whether it's gameplay. Games come in a fixed random order, and some come back later for a blind re-label.

Two labels come out of this:

- **Game label:** the official rating mapped to `anak`, `remaja` or `dewasa`, with PEGI first and ESRB as the fallback.
- **Screenshot label (`visual_age_v2`):** a fixed rule over the tags. This is what the models predict, since a rated-18 game can still have plenty of harmless screenshots.

The modelling set is the gameplay screenshots with a visual age, where `anak` screenshots only come from `anak` games: 6,955 screenshots from 2,107 games.

## 4. Split

One train, validation and test split, grouped by developer and stratified by class (`StratifiedGroupKFold`, fixed seed): 4,768 train, 795 validation and 1,392 test screenshots. Its SHA-256 is pinned in `experiments/splits/README_holdout.md`, so it can be checked before anything runs.

Every model is trained twice: once on the original training images, and once with two augmented copies (flip, crop, brightness and contrast, JPEG recompression) of each adult training image added. Validation and test only ever see originals.

## 5. Models

| Family | What it is |
| --- | --- |
| Classical | 3,367 handcrafted features (color, texture, edges including HOG, and a few global stats) with LinearSVC, SVC RBF, logistic regression, random forest, gradient boosting, KNN, naive Bayes, plus dummy baselines |
| Frozen embeddings | MobileNetV3-L, ResNet-50, VGG16, CLIP ViT-B/16, PE-Core B-16 and PE-Core L-14-336 as fixed feature extractors, with a logistic regression head |
| Small CNN | A 4-block CNN trained from scratch, with a fixed config and with a 12-config search |
| Full fine-tuning | MobileNetV3-L, ResNet-50 and VGG16 with every layer trained |
| LoRA | Low-rank adapters on the frozen backbones (PE-Core attention, CNN convolutions), with the head warm-started from the frozen model |

Networks train with class-weighted cross-entropy, mixed precision, early stopping on validation macro F1, and letterboxed 224 x 400 input (PE-Core uses its own input size).

## 6. Selection

Each model picks its hyperparameters, and each network its best epoch, by validation macro F1. Ties go to the first config in the grid. There's no refit on train plus validation, and the test set plays no part in any choice: test screenshots are predicted without their labels and the predictions are saved first.

## 7. Scoring

Test labels are read only after all choices are saved, and the scoring script refuses to run twice. Each model gets accuracy, macro precision, recall and F1, and per-class scores. Confidence intervals come from a paired bootstrap over the 391 test games (2,000 resamples, the same resamples for every model), which also gives the paired differences between models.

Full numbers are in [results](results.md).
