import streamlit as st

from model import MODELS, predict

st.title("Heart disease and diabetes risk demo")
st.warning("A machine-learning demo, not a medical test. Do not make health decisions from it.")

condition = st.radio("Condition", list(MODELS), format_func=lambda k: MODELS[k]["title"], horizontal=True)
spec = MODELS[condition]
st.caption("Studied in " + spec["population"])
labels = {f["key"]: f["label"] for f in spec["fields"]}

with st.form(condition):
    values = {}
    for field in spec["fields"]:
        label = field["label"] + (" (optional)" if field["optional"] else "")
        settings = {"label": label, "key": f"{condition}-{field['key']}", "help": field["help"] or None}
        if "options" in field:
            names = {value: text for text, value in field["options"]}
            values[field["key"]] = st.selectbox(options=list(names), index=None, format_func=names.get, **settings)
        else:
            values[field["key"]] = st.number_input(value=None, **settings)
    submitted = st.form_submit_button("Estimate")

if submitted:
    try:
        result = predict(condition, values)
    except ValueError as error:
        st.error(str(error))
    else:
        side = "Above" if result["flagged"] else "Below"
        st.metric(f"Estimated chance of {spec['outcome']}", f"{result['probability']:.0%}")
        st.success(f"{side} the screening cut-off of {result['threshold']:.0%}.")
        st.caption("Among patients like those studied. It is not your personal risk.")
        if result["assumed"]:
            st.info("Typical values were assumed for: " + ", ".join(labels[k] for k in result["assumed"]))
        if result["unusual"]:
            st.info("Outside what the study saw, so less reliable: "
                    + ", ".join(labels[k] for k in result["unusual"]))
        st.write("**What moved this estimate most**, compared with the average study patient:")
        for key, effect in result["factors"][:4]:
            st.write(f"- {labels[key]}: {'raises' if effect > 0 else 'lowers'} it")
