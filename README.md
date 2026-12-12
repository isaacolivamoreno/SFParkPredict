# SF Park Predict

A parking finder for San Francisco. Pick a destination and an arrival time, and see how full nearby metered blocks are likely to be, on a map and in a ranked list.

Predictions come from a model trained on the historical SFpark sensor data (2011 to 2013), so they describe typical patterns, not live availability.

More about the project: https://isaacoliva.io/projects/sfparkpredict/

## Run it

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## What is in here

- `dashboard.py`: the Streamlit app (entry point).
- `assets/`: stylesheet and icon.
- `.streamlit/config.toml`: theme and app settings.
- `final_project.py`, `models/`: data loading and the prediction model.
- `data/raw/`: the sensor sample, weather, events and SFMTA blockface files the model needs.
