# NASA Near-Earth Asteroid Hazard Tracker

## About Dataset

This project analyzes real Near-Earth Object (NEO) close-approach telemetry pulled from the official NASA NeoWs (Near Earth Object Web Service) REST API across 12 consecutive 7-day paginated windows (84 days total, 412 unique asteroid close approaches). Raw values from the API include estimated diameter bounds in meters, miss distance in kilometers, relative velocity in kilometers per hour, absolute magnitude ($H$), orbiting body, and NASA's Potentially Hazardous Asteroid (PHA) flag.

A key domain detail in NASA's NeoWs data is that asteroid diameter is reported as an uncertain range (`diameter_min_m` to `diameter_max_m`) derived from brightness rather than a single exact measurement, and `miss_km` is normalized into lunar distances ($\text{miss\_km} / 384{,}400$) so proximity is immediately interpretable. In addition, the PHA classification reflects orbital proximity and size thresholds rather than an impact prediction.

In the notebook workflow, we preprocess numerical and categorical features with `StandardScaler` and `OneHotEncoder` inside a scikit-learn `ColumnTransformer`, compare logistic regression (unregularized and with Ridge L2 / Lasso L1 regularization), tree ensembles, KNN, SVC, Gaussian Naive Bayes, XGBoost, and a PyTorch LSTM, and export only the single best generalized pipeline to `asteroid_model.pkl` alongside `cleaned_asteroids.csv`.

## Dataset Features

- **id:** Unique NASA JPL small-body identifier.
- **name:** Official asteroid designation or name.
- **date:** Close-approach date (`YYYY-MM-DD`).
- **diameter_min_m:** Lower bound of estimated asteroid diameter in meters.
- **diameter_max_m:** Upper bound of estimated asteroid diameter in meters.
- **diameter_mid_m:** Midpoint of the estimated diameter range in meters.
- **diameter_uncertainty_m:** Width of the diameter estimate range (`diameter_max_m - diameter_min_m`) in meters.
- **miss_km:** Closest Earth approach distance in kilometers.
- **lunar_distances:** Miss distance expressed in Earth-to-Moon distances (`miss_km / 384400`).
- **speed_kmh:** Relative approach velocity in kilometers per hour.
- **absolute_magnitude_h:** Intrinsic brightness magnitude ($H$).
- **orbiting_body:** Reference body for the close approach (categorical).
- **approach_month:** Calendar month of close approach (categorical).
- **hazardous:** Target binary classification (`1` for Potentially Hazardous Asteroid, `0` otherwise).

## Potential Applications

- Interactive near-Earth object monitoring dashboard with unit-normalized distances and uncertainty-aware size plots.
- Screening and prioritizing large, fast-moving close approaches for follow-up orbital observation.
- Automated near-Earth asteroid hazard classification using physical and orbital telemetry.

## Learning Objectives

- Paginate date-bounded REST APIs safely with caching and `.env` key management.
- Build leak-free `ColumnTransformer` pipelines combining `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`.
- Evaluate and select the best generalized supervised classifier using accuracy, confusion matrices, classification reports, and train-test generalization gaps rather than overfitting training accuracy.

## Dataset Characteristics

- **Source:** Official NASA NeoWs Feed API (`https://api.nasa.gov/neo/rest/v1/feed`), pulled across 12 weekly windows ending `2026-10-18`.
- **Records:** 412 close-approach asteroid observations (362 non-hazardous, 50 potentially hazardous).
- **Format:** Tabular CSV (`data/neo_asteroids_raw.csv` and `cleaned_asteroids.csv`) with zero missing target labels.
- **Domain:** Planetary defense and orbital telemetry.

This project pairs reproducible notebook-first cleaning and model selection in `EDA.ipynb` with an interactive dashboard in `app.py`.

## Live App

Explore the deployed interactive dashboard on Streamlit Community Cloud: https://nasaasteroidhazardtracker-cxqrbz9b28izum5jey6f9m.streamlit.app/
