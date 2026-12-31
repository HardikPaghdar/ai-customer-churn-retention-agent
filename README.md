# AI Customer Churn & Retention Agent

![CI](https://github.com/HardikPaghdar/ai-customer-churn-retention-agent/actions/workflows/ci.yml/badge.svg)

Score fictional subscription accounts by modeled churn risk, explain the signals, and prepare retention actions for human review.

**Interactive local AI case study** · Python · NumPy · FastAPI · SQLite · browser dashboard · no API key

## Live application screenshots

Captured from the running FastAPI dashboard in a real Chromium browser via the [successful GitHub Actions workflow](https://github.com/HardikPaghdar/ai-customer-churn-retention-agent/actions/runs/52907329651). All data is synthetic.

### Workflow result

![Actual dashboard after running the sample](docs/images/browser-workflow.png)

### Human review recorded

![Actual dashboard after confirmation](docs/images/browser-confirmed.png)

[Mobile screenshot](docs/images/browser-mobile.png) · [API execution report](docs/images/workflow.png) · [API review report](docs/images/confirmed.png)

The API reports are rendered from executed API responses rather than mock application screenshots.

## Case study
A subscription business wants a transparent customer success queue that identifies fictional accounts with elevated modeled 30-day churn risk and proposes next actions before any outreach. The dashboard ranks accounts, highlights risk signals, groups by severity, and shows the monthly recurring revenue associated with high-scored accounts.

### Demo scenarios
- Mixed cohort: five fictional accounts show high, moderate and low risk. Review their model contributions, usage change and tailored follow-up suggestions.
- Healthy cohort: the clean fixture contains engaged accounts and creates a routine monitoring plan.
- Custom synthetic cohort: input 1–20 fictional customer accounts. Duplicate IDs, invalid currency and out-of-range values are rejected.
- Human review: record the retention plan in SQLite. No emails, CRM modifications, discounts or billing actions happen.

The model uses actual fitted logistic regression on seeded synthetic 30-day churn labels. High-risk MRR is the exact sum of recurring revenue for accounts in the high tier; it is not an estimate of lost revenue.

## Workflow

```mermaid
flowchart LR
    A[Load fictional data] --> B[Validate and extract features]
    B --> C[Fitted logistic model]
    C --> D[Risk tier and explainable evidence]
    D --> E{Human review}
    E --> F[Record local plan]
    F --> G[SQLite audit and JSON export]
```

## Quick start

```bash
git clone https://github.com/HardikPaghdar/ai-customer-churn-retention-agent.git
cd ai-customer-churn-retention-agent
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open [http://localhost:8000](http://localhost:8000). Click **Load sample**, then **Run workflow**; inspect the result and record the available review action. Runs persist locally in SQLite and can be exported as JSON. The app is designed for trusted local use only, with no authentication; use fictional inputs.

## Sample data and REST API

- [Default JSON sample](examples/sample.json) · [CSV rows](examples/sample.csv)
- [Clean JSON sample](examples/clean.json) · [CSV rows](examples/clean.csv)

```bash
curl -X POST http://localhost:8000/api/runs \
  -H 'Content-Type: application/json' \
  --data @examples/sample.json
```

[Swagger UI](http://localhost:8000/docs) (while server is running) · [API guide](docs/API.md) · [Postman collection](docs/postman_collection.json) · [Model card](docs/MODEL_CARD.md)

## Testing

```bash
python -m unittest discover -s tests -v
pip install playwright
python -m playwright install chromium
python scripts/capture_browser.py
```

CI runs the backend test suite and a real Chromium browser test covering the sample calculation, chart validation, human review, JSON download, persistence and mobile layout. Screenshots are generated from the actual browser workflow in `browser-screenshots/`.

## Docker

```bash
docker build -t ai-customer-churn-retention-agent .
docker run --rm -p 127.0.0.1:8000:8000 ai-customer-churn-retention-agent
```

Local database is ephemeral in the disposable container unless storage is configured. Set `DEMO_DB` to an appropriate writable local file path if needed (see `.env.example`). 

## Project structure

- `app.py` — API routes, SQLite history and approval
- `engine.py` — model, feature extraction, risk and actions
- `common.py` — deterministic logistic training and validation
- `static/` — dashboard and charts
- `demo.json`, `examples/` — generated fictional scenarios
- `tests/`, `scripts/` — API, model and browser validation
- `docs/` — API, model card and visual artifacts

## Scope and limitations

This is an educational prototype, not a production system or a real customer case study. It uses only synthetic data and outcomes, no external services and no autonomous execution. Model scores are demonstration outputs, not validated probabilities. Do not submit sensitive data. See the [model card](docs/MODEL_CARD.md) for evaluation and limitations.
