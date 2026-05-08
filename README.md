# Bakery Demand Forecasting

Machine learning project for reducing bakery food waste by forecasting expected product demand from historical sales patterns. The goal is to help a bakery plan production more intelligently: for example, if Wednesdays are usually quieter, the model can recommend baking fewer items for that day.

## Project Goal

Bakery shops often lose money and create avoidable food waste when too much stock remains unsold at the end of the day. This project converts transaction-level bakery sales into daily item demand and trains a model that recommends production quantities for each product based on calendar patterns such as weekday and weekend behavior.

## What It Does

- Cleans historical bakery transaction data.
- Aggregates sales into daily totals by item.
- Builds weekday/weekend features for demand forecasting.
- Compares multiple regression models to predict demand for bakery items.
- Saves the best model for the Flask prediction app.
- Serves predictions through a Flask web app suitable for Render deployment.

## Repository Structure

```text
bakery-demand-forecasting/
  app.py
  mlmodel.pkl
  model_metrics.csv
  requirements.txt
  render.yaml
  data/
    raw/
      bakery_sales_revised.csv
    processed/
      daily_item_totals.csv
  notebooks/
    bakery-demand-forecasting-exploration.ipynb
    bakery-demand-model-comparison.ipynb
  src/
    train_model.py
  templates/
    index.html
```

## Dataset

The dataset contains bakery transactions with item names, transaction timestamps, period of day, and weekday/weekend labels. The processed dataset pivots transactions into one row per date, with each bakery item represented as a daily demand column.

## Modeling Approach

The cleaned model uses:

- `Weekday_num`: numeric day of week
- `Weekend`: binary weekend flag
- Month, day, and ISO week-of-year
- Total demand lag features
- Total demand rolling averages
- Product-level lag and rolling features for the highest-volume bakery items

The training script compares four models:

- Ridge Regression
- Random Forest Regressor
- Extra Trees Regressor
- Histogram Gradient Boosting Regressor

The best model is selected by lowest Mean Absolute Error (MAE), because bakery production planning cares most about how many items the recommendation is off by. In the current cleaned run, `random_forest` performs best by MAE and is saved to `mlmodel.pkl`.

Current comparison results are saved in `model_metrics.csv`. The model is a stronger portfolio prototype than the first weekday/weekend-only version, but future work can still improve it with holidays, weather, promotions, closing days, and longer historical data.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_model.py
python app.py
```

Open `http://127.0.0.1:5000`.

## Render Deployment

This project includes `render.yaml` for deployment as a Render web service.

```bash
gunicorn app:app
```

## Notes

The cleaned version intentionally excludes generated folders, local environment files, notebook checkpoints, `node_modules`, and database credentials. The original exploratory work included MongoDB experiments, but credentials and unfinished login scaffolding are not part of this public portfolio repo.
