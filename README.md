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


## Original AWS deployment design

The original project used a staging deployment and manual approval to check a containerized Flask forecasting service before release. Terraform defined the infrastructure for both environments. The diagram summarizes the design described in the project methodology. The code in this repository runs the synthetic demo locally.

```mermaid
flowchart TD
    A[GitHub commit] --> B[AWS CodePipeline]
    B --> C[CodeBuild builds Docker image]
    C --> D[Staging ECR]
    D --> E[Staging Lightsail]
    E --> F[Staging checks]
    F --> G[Manual approval via SNS notification]
    G --> H[CodeBuild promotes image]
    H --> I[Production ECR]
    I --> J[Production Lightsail]
```

In the original design, a POST request reached the production Flask service, which read input data from S3, ran the model, and returned predictions. The local API takes a list of months in the request body. To ensure that production receives the exact image checked in staging, record its digest at build time and promote that digest after approval.

## Original dataset

The original project materials describe 132 monthly observations with call counts for healthcare, telecom, banking, technology, and insurance, plus counts of phone lines and channels. The synthetic demo uses month as its only model input. The evaluation above uses the generated series, and reproducing it requires no external dataset.

## Source and attribution


This demo adapts the supplied Gaussian process forecasting and AWS MLOps project. The original dataset, credentials, pretrained model, and deployment configuration are outside this demo. The original project source and individual contributions should be credited here once confirmed.
