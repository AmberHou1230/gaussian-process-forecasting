# Gaussian Process Forecasting

Forecast monthly call volumes with a Gaussian process and serve predictions with uncertainty through a small Flask API. This standalone demo uses synthetic data and runs without AWS.

![Gaussian process forecast and uncertainty on a synthetic 12-month holdout](forecast.png)

## Evaluation

The demo generates 132 monthly observations with a linear trend, annual seasonality, and seeded noise. It fits on the first 120 months and compares forecasts on the final 12 months with a seasonal baseline that repeats the same month from the prior year. Training and inference use the same time encoding.

| Model | Holdout MAE (calls) |
| --- | ---: |
| Gaussian process | 19.5 |
| Same month last year | 39.9 |

These results are from one synthetic series and one chronological split. The intervals show model uncertainty and were not calibrated on real call volume data.

## Run locally

Use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python forecast.py
flask --app app run
```

Training writes the forecast plot, holdout predictions, and fitted model to `artifacts/`.

```bash
curl http://localhost:5000/check
curl http://localhost:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{"months":["2025-01","2025-02"]}'
```

The response contains a predictive mean and standard deviation for each requested month. The Dockerfile provides a local container demo with the same training step.

## AWS deployment design

The source project explored a staging-to-production release flow with Terraform, CodePipeline, CodeBuild, ECR, and Lightsail. In that design, the API reads forecast inputs from S3 and a manual approval controls promotion after staging validation. This repository contains the synthetic local demo. For a future AWS deployment, promote a specific image digest so that approval applies to the exact artifact tested in staging.

## Source and attribution

This demo adapts the supplied Gaussian process forecasting and AWS MLOps project. The original dataset, credentials, pretrained model, and deployment configuration are outside this demo. The original project source and individual contributions should be credited here once confirmed.
