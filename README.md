# Game Age Rating from Screenshots

**Live demo:** [hephagamepredict.farhankf.my.id](https://hephagamepredict.farhankf.my.id): browse the dataset and research, or try a prediction.

A research project on one question: can you tell a game's age rating (kids, teens, adults) just by looking at its screenshots?

## Background

Plenty of games on Steam, especially small indie ones, never get a PEGI or ESRB rating. Almost all of them have store screenshots, though. So the idea is simple: collect games that do have a rating, label what their screenshots actually show, and see how far models can get at guessing the age group from the pictures alone.

The work covers the whole path: scraping Steam, annotating screenshots, and comparing models from plain color and texture features up to large vision models with frozen embeddings, full fine-tuning, and LoRA.

The three age groups keep their Indonesian names throughout the repo: `anak` (kids), `remaja` (teens), `dewasa` (adults).

## Results

Test macro F1 on 1,392 held-out screenshots from 391 games:

| Model | Test macro F1 |
| --- | --- |
| PE-Core L-14-336, frozen | 0.798 |
| PE-Core L-14-336, LoRA | 0.797 |
| PE-Core B-16, frozen | 0.787 |
| CLIP ViT-B/16, frozen | 0.775 |
| ResNet-50, full fine-tuning | 0.704 |
| LinearSVC on handcrafted features | 0.519 |

![Test macro F1](experiments/reports/figures_holdout/test_macro_f1.png)

Big pretrained vision models do most of the work out of the box; fine-tuning them barely moves the score. Adult content stays the hardest class to get right.

## Structure

```
apps/scraper/     Steam scraper and annotation platform
apps/dashboard/   dashboard that shows the dataset, the research and live predictions
dataset/          what the dataset holds and how to get it
experiments/      data, splits, code and results of the research
notebooks/        the full research notebook, ready for Colab
scripts/          screenshot downloader
docs/             methodology and full results
```

## Docs

- [Dataset](dataset/README.md)
- [Methodology](docs/methodology.md)
- [Results](docs/results.md)
- [Experiments](experiments/README.md)
- [Scraper](apps/scraper/README.md)
- [Dashboard](apps/dashboard/README.md)
- [Dashboard (live)](https://hephagamepredict.farhankf.my.id)
- Notebook: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Blazing-Falcon/game-age-classification/blob/main/notebooks/notebook_riset_lengkap.ipynb)

## AI Use

Parts of the code and docs were written with help from AI coding assistants. The research question and modelling decisions are the author's own.

## License

Code is MIT, labels and annotations are CC BY 4.0. See [LICENSE](LICENSE).
