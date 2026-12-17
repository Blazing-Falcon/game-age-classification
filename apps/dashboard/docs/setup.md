# Setup and Running

These steps run the same dashboard as the [live site](https://hephagamepredict.farhankf.my.id),
with the same dataset and models. They assume Linux with Docker.

## What to Download

| File | Size | What's in it |
| --- | --- | --- |
| [`dataset_20261125_102221.zip`](https://hephagamepredict.farhankf.my.id/dataset/download/dataset_20261125_102221.zip) | 1.24 GB | Screenshots, labels and annotations |
| [`dashboard-models.zip`](https://github.com/Blazing-Falcon/game-age-classification/releases/download/dashboard-v1/dashboard-models.zip) | 435 MB | PE-Core B-16 and the fine-tuned ResNet-50 |
| [`dashboard-data.zip`](https://github.com/Blazing-Falcon/game-age-classification/releases/download/dashboard-v1/dashboard-data.zip) | 50 MB | The database, plus a few screenshots and two figures that the dataset zip and repo leave out |

Unpacked, with the zips kept, everything takes about 3.5 GB, plus the Docker image.

## Get the Data and Models

```sh
git clone https://github.com/Blazing-Falcon/game-age-classification.git
cd game-age-classification/apps/dashboard
mkdir -p data/exports

curl -L -o data/exports/dataset_20261125_102221.zip https://hephagamepredict.farhankf.my.id/dataset/download/dataset_20261125_102221.zip
curl -L -o data/dashboard-models.zip https://github.com/Blazing-Falcon/game-age-classification/releases/download/dashboard-v1/dashboard-models.zip
curl -L -o data/dashboard-data.zip https://github.com/Blazing-Falcon/game-age-classification/releases/download/dashboard-v1/dashboard-data.zip
```

Check the downloads. Every line should end with `OK`:

```sh
sha256sum -c <<'EOF'
20cb1514c2313e3f7f4424631d55dce1a5ba870636d43539ced49fe60895f49a  data/exports/dataset_20261125_102221.zip
3547bd41e3b5bb9e7d62c4d35d1e2f25f0d1a8ee7c5d45bf2a4f9bc6f61b476f  data/dashboard-models.zip
48395e0e6fe5e0ecdd9c256c5158daba398203c3a5f47a005e8c64acab3b5130  data/dashboard-data.zip
EOF
```

Unpack them and create the config:

```sh
unzip -q data/exports/dataset_20261125_102221.zip -d data/exports
unzip -q data/dashboard-models.zip -d data
unzip -q data/dashboard-data.zip -d data
cp config.example.yaml config.yaml
```

The folder should now look like this:

```
data/
  db/app.sqlite
  bundles/pe_core_b16/
  bundles/resnet50_ft/
  exports/dataset_20261125_102221/        CSV files, manifest.json and images/
  exports/dataset_20261125_102221.zip     served by the Download button
  research/figures/
config.yaml
```

## Run

```sh
docker compose up --build
```

Open `http://127.0.0.1:8000`. The example config works as it is. The first prediction takes
longer because the model loads on demand.

### Without Docker

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync --frozen --no-dev
uv run --no-dev uvicorn app.main:app --port 8000 --workers 1
```

## Options

- `APP_PORT` changes the port, and `APP_PASSWORD` turns on HTTP Basic authentication. Both can go
  in `.env`; see `.env.example`.
- Paths in `config.yaml` are relative to that file. `APP_CONFIG` points the app at another one.
- Without `data/bundles/`, everything except Predict still works.

## If It Doesn't Start

| Message | Fix |
| --- | --- |
| `Config file not found` | Copy `config.example.yaml` to `config.yaml`. |
| `Dataset export folder not found` | Unzip the dataset into `data/exports/`, not `data/`. |
| `Cannot read database revision` | Check that `data/db/app.sqlite` exists. In Docker, user 1000 must be able to read `data/`. |
| A checksum error for a bundle | Download `dashboard-models.zip` again and unpack it over the old files. |
