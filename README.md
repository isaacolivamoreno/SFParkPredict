# SF Park Predict

A map-first parking forecast for San Francisco. Pick a place, a day and a time, and see which nearby blocks are predicted to have parking open, colored on the map and ranked in a list.

Predictions come from a model trained on historical SFpark sensor data (2011 to 2013). They are not live availability.

More about the project: https://isaacoliva.io/projects/sfparkpredict/

## Run it

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## What is in here

- `dashboard.py` - the Streamlit app (entry point).
- `ui/theme.css` - the app's visual design.
- `.streamlit/config.toml` - theme colors and chrome settings.
- `final_project.py` and `models/` - data preparation and the prediction model.
- `data/` - the sensor history, weather, events and SFMTA block geometry the model uses.
