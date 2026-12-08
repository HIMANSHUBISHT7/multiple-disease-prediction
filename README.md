# Multiple Disease Prediction

A Streamlit app with three forms (heart disease, diabetes, stroke) that each run a saved
scikit-learn model on the values you type in.

> **Not medical advice.** This is a student machine-learning project. Do not use it to make any
> health decision.

**Tech:** Python, scikit-learn, Streamlit.

## Run
Needs Python 3.11 or 3.12.
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run it from the project folder, because the model files are loaded by relative path.
Test with `pip install pytest && pytest`.

## Known limitations
- The training code and datasets are not in this repository, so the models cannot be reproduced or
  evaluated from here.
- **Stroke "work type" codes are unverified.** The values stored in the model do not line up with the
  app's list, so that input may be interpreted wrongly.
- The meaning of the thalassemia codes 1, 2 and 3 is not documented.
- Only negative numbers are rejected; unrealistic large values are still accepted.
- The tests check that the app works, not that the predictions are right.
