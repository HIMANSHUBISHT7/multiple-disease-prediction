# Multiple Disease Prediction

A Streamlit app with three forms (heart disease, diabetes, stroke) that each run a saved
scikit-learn model on the values you type in.

> **Not medical advice.** This is a student machine-learning project. Do not use it to make any
> health decision.

**[Try the live demo](https://himanshubisht7.github.io/multiple-disease-prediction/)**. It runs in your browser and sends nothing anywhere.

**Tech:** Python, scikit-learn, Streamlit.

## Run
Needs Python 3.11 or 3.12.
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run it from the project folder, because the model files are loaded by relative path.
Test with `pip install pytest && pytest`.

## The heart model's classes
In this model, class **0 means disease** and class 1 means healthy. Exercise angina, ST depression and
more blocked vessels all push towards class 0, and the widely shared Kaggle copy of the UCI heart data
is known to have its target flipped. The app used to read it the other way round.

## Web demo
`docs/` is a static page for GitHub Pages. The three models are linear, so the page applies their
weights directly and gives the same answers. Run `python build_demo.py` after replacing a model.

## Known limitations
- The training code and datasets are not in this repository, so the models cannot be reproduced or
  evaluated from here.
- **Stroke "work type" codes are unverified.** The values stored in the model do not line up with the
  app's list, so that input may be interpreted wrongly.
- The meaning of the thalassemia codes 1, 2 and 3 is not documented.
- Only negative numbers are rejected; unrealistic large values are still accepted.
- The tests check that the app works, not that the predictions are right.
