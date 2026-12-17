# Dashboard

A dashboard built to show off the research. It has three parts:

- **Dataset:** browse the games, screenshots, labels and annotations, and download the export.
- **Research:** the results, charts and comparisons from the experiments, and how well the explanation maps hold up.
- **Predict:** upload a few screenshots of a game and get its likely age group from PE-Core B-16 or a fine-tuned ResNet-50, with Grad-CAM and LIME maps that show what the model looked at.

It's read-only: no scraping, annotating or editing happens here. It works in Indonesian and English.

## Structure

```
app/            web app and prediction worker
research/       frozen snapshot of the results the research pages read
migrations/     database migrations (Alembic)
scripts/        snapshot builder, model checks, benchmark
tests/          tests
config.example.yaml, docker-compose.yml, Dockerfile
```

## Docs

- [Setup and running](docs/setup.md)
- [Model bundles](docs/model-bundle.md)
- [Explanations](docs/explanations.md)
