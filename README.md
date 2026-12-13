# Gaussian Process Forecasting

Forecast monthly call volumes with a Gaussian process and serve predictions with uncertainty through a small Flask API. This standalone demo uses synthetic data and runs without AWS.

![Gaussian process forecast and uncertainty on a synthetic 12-month holdout](forecast.png)

## Model and evaluation

The Gaussian process combines a trend term, an annual periodic kernel, and a noise term. The demo generates 132 monthly observations with a linear trend, annual seasonality, and seeded noise. It fits on the first 120 months and compares forecasts on the final 12 months with a seasonal baseline that repeats the same month from the prior year. Training and inference use the same time encoding.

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

## Original AWS deployment

### Aim

Deploy a containerized Gaussian process time-series model on AWS Lightsail. Automate the release workflow while keeping staging and production separate so a reviewer can validate the forecasting API before approving a production release.

### Approach

1. **Provision infrastructure.** Terraform configures CodePipeline, CodeBuild, ECR, Lightsail container services, and S3 for the deployment workflow.
2. **Trigger the pipeline from GitHub.** A commit starts CodePipeline, which packages the application source and sends it to CodeBuild.
3. **Build and validate in staging.** CodeBuild builds the Docker image and pushes it to staging ECR. Lightsail runs the image in staging, and Amazon SNS notifies the reviewer that manual approval is needed after validation.
4. **Promote the approved image.** Production CodeBuild reuses the approved staging image, pushes it to production ECR, and deploys the Flask API on production Lightsail.
5. **Serve forecasts.** A POST request triggers the production Flask API to read input data from S3, run the Gaussian process model, and return predictions.

### Architecture Diagram

![Original AWS architecture diagram showing source control, staging, manual approval, and production inference](aws-architecture.png)

*Source: the project’s Solution Methodology document.*

The local demo accepts a list of months in the request body. For a future cloud release, record the container image digest at build time so approval applies to the exact image promoted to production.

## Original dataset

The original project materials describe 132 monthly observations with call counts for healthcare, telecom, banking, technology, and insurance, plus counts of phone lines and channels. The synthetic demo uses month as its only model input. The evaluation above uses the generated series, and reproducing it requires no external dataset.

## Source and attribution

This demo adapts the supplied Gaussian process forecasting and AWS MLOps project. The original project source and individual contributions should be credited here once confirmed.
