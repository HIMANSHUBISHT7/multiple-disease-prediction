# Multiple Disease Prediction

A Streamlit app with three forms (heart disease, diabetes, stroke) that each run a saved
scikit-learn model on the values you type in.

> **Not medical advice.** This is a student machine-learning project. Do not use it to make any
> health decision.

**Tech:** Python, scikit-learn, Streamlit.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run it from the project folder, because the model files are loaded by relative path.

## Known limitations
- The training code and datasets are not in this repository, so the models cannot be reproduced or
  evaluated from here.
- Inputs are free text with no range checks.
- Dependency versions are not pinned, so a newer scikit-learn may not load the saved models.
- No tests.
