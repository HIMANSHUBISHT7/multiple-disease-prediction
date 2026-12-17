import pickle
import numpy as np
import streamlit as st
from streamlit_option_menu import option_menu

# Loading the saved models
heart_disease_model = pickle.load(open(r'trained_heart_disease_model.sav', 'rb'))
diabetes_model = pickle.load(open(r'trained_diabeties_model.sav', 'rb'))
stroke_model = pickle.load(open(r'trained_brain_stroke_model.sav', 'rb'))

# Sidebar for navigation
with st.sidebar:
    selected = option_menu('Disease Prediction System',
                           ['Home',
                            'Heart Disease Prediction',
                            'Diabetes Prediction',
                            'Stroke Prediction'],
                           icons=['house', 'heart', 'person', 'activity'],
                           default_index=0)
    st.warning('Student project. Not medical advice: do not make health decisions from these results.')

# Home page
if selected == 'Home':
    st.title('Welcome to the Disease Prediction System')
    st.write("""
        This application helps in predicting the likelihood of various diseases based on user input data.
        \nSelect a prediction option from the sidebar to get started.
        \nThe available options are:
        - **Heart Disease Prediction**
        - **Diabetes Prediction**
        - **Stroke Prediction**
        \nMake sure to enter accurate data to get the best predictions.
    """)
    st.image("health-medical-healthcare-health.jpg", use_container_width=True)

# Heart Disease Prediction Page
if selected == 'Heart Disease Prediction':
    st.title('Heart Disease Prediction')
    st.write("""
        This section allows you to input your health data to predict the likelihood of heart disease.
        \nPlease provide accurate values for each of the following health metrics.
    """)

    # Splitting the input fields into two columns for better layout
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input('Age', min_value=0.0, max_value=120.0, value=None)
        sex = st.selectbox('Sex (1 = male; 0 = female)', [0, 1], index=None)
        cp = st.selectbox('Chest Pain Type (cp)', [0, 1, 2, 3], index=None)
        trestbps = st.number_input('Resting Blood Pressure (trestbps in mm Hg)', min_value=0.0, value=None)
        chol = st.number_input('Cholesterol (chol in mg/dl)', min_value=0.0, value=None)
        fbs = st.selectbox('Fasting Blood Sugar (fbs > 120 mg/dl, 1 = true; 0 = false)', [0, 1], index=None)
        restecg = st.selectbox('Resting Electrocardiographic Results (restecg)', [0, 1, 2], index=None)

    with col2:
        thalach = st.number_input('Maximum Heart Rate Achieved (thalach)', min_value=0.0, value=None)
        exang = st.selectbox('Exercise Induced Angina (exang, 1 = yes; 0 = no)', [0, 1], index=None)
        oldpeak = st.number_input('ST Depression Induced by Exercise Relative to Rest (oldpeak)', min_value=0.0, value=None)
        slope = st.selectbox('Slope of the Peak Exercise ST Segment (slope)', [0, 1, 2], index=None)
        ca = st.selectbox('Number of Major Vessels Colored by Fluoroscopy (ca)', [0, 1, 2, 3, 4], index=None)
        thal = st.selectbox('Thalassemia code (thal): 1, 2 or 3, as in the training data', [1, 2, 3], index=None)

    # Prediction logic
    heart_disease_diagnosis = ''

    if st.button('Heart Disease Test Result'):
        try:
            # Convert input data to float
            input_data = [
                float(age),
                float(sex),
                float(cp),
                float(trestbps),
                float(chol),
                float(fbs),
                float(restecg),
                float(thalach),
                float(exang),
                float(oldpeak),
                float(slope),
                float(ca),
                float(thal)
            ]

            # Make a prediction
            heart_disease_prediction = heart_disease_model.predict([input_data])

            # The model was trained with class 0 = disease and class 1 = healthy (see README)
            if heart_disease_prediction[0] == 0:
                heart_disease_diagnosis = 'The patient is likely to have heart disease.'
            else:
                heart_disease_diagnosis = 'The patient is not likely to have heart disease.'

        except (TypeError, ValueError):  # TypeError: a field left empty
            heart_disease_diagnosis = 'Please enter valid numeric values for all fields.'

        st.success(heart_disease_diagnosis)

# Diabetes Prediction Page
if selected == 'Diabetes Prediction':
    st.title('Diabetes Prediction')
    st.write("""
        This section allows you to input your health data to predict the likelihood of diabetes.
        \nPlease provide accurate values for each of the following health metrics.
    """)

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input('Pregnancies', min_value=0.0, value=None)
        glucose = st.number_input('Glucose Level', min_value=0.0, value=None)
        blood_pressure = st.number_input('Blood Pressure (mm Hg)', min_value=0.0, value=None)
        skin_thickness = st.number_input('Skin Thickness (mm)', min_value=0.0, value=None)

    with col2:
        insulin = st.number_input('Insulin Level (mu U/ml)', min_value=0.0, value=None)
        bmi = st.number_input('BMI (Body Mass Index)', min_value=0.0, value=None)
        diabetes_pedigree_function = st.number_input('Diabetes Pedigree Function', min_value=0.0, value=None)
        age = st.number_input('Age', min_value=0.0, max_value=120.0, value=None)

    # Prediction logic
    diab_diagnosis = ''

    if st.button('Diabetes Test Result'):
        try:
            # Convert input data to float
            input_data = [
                float(pregnancies),
                float(glucose),
                float(blood_pressure),
                float(skin_thickness),
                float(insulin),
                float(bmi),
                float(diabetes_pedigree_function),
                float(age)
            ]

            # Make a prediction
            diab_prediction = diabetes_model.predict([input_data])

            if diab_prediction[0] == 1:
                diab_diagnosis = 'The patient is likely to have diabetes.'
            else:
                diab_diagnosis = 'The patient is not likely to have diabetes.'

        except (TypeError, ValueError):  # TypeError: a field left empty
            diab_diagnosis = 'Please enter valid numeric values for all fields.'

        st.success(diab_diagnosis)

# Stroke Prediction Page
if selected == 'Stroke Prediction':
    st.title('Stroke Prediction')
    st.write("""
        This section allows you to input your health data to predict the likelihood of a stroke.
        \nPlease provide accurate values for each of the following health metrics.
    """)

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox('Gender (1 = Male, 0 = Female)', [0, 1], index=None)
        age = st.number_input('Age', min_value=0.0, max_value=120.0, value=None)
        hypertension = st.selectbox('Hypertension (1 = Yes, 0 = No)', [0, 1], index=None)
        heart_disease = st.selectbox('Heart Disease (1 = Yes, 0 = No)', [0, 1], index=None)
        ever_married = st.selectbox('Ever Married (1 = Yes, 0 = No)', [0, 1], index=None)

    with col2:
        work_type = st.selectbox('Work Type (0 = Private, 1 = Self-employed, 2 = Govt Job, 3 = Children, 4 = Never worked)', [0, 1, 2, 3, 4], index=None, help='Unverified: the training code is missing, so these codes may not match the model.')
        residence_type = st.selectbox('Residence Type (1 = Urban, 0 = Rural)', [0, 1], index=None)
        avg_glucose_level = st.number_input('Average Glucose Level (mg/dL)', min_value=0.0, value=None)
        bmi = st.number_input('BMI (Body Mass Index)', min_value=0.0, value=None)
        smoking_status = st.selectbox('Smoking Status (0 = Never smoked, 1 = Formerly smoked, 2 = Smokes, 3 = Unknown)', [0, 1, 2, 3], index=None)

    # Prediction logic
    stroke_diagnosis = ''

    if st.button('Stroke Test Result'):
        try:
            # Convert input data to float
            input_data = [
                float(gender),
                float(age),
                float(hypertension),
                float(heart_disease),
                float(ever_married),
                float(work_type),
                float(residence_type),
                float(avg_glucose_level),
                float(bmi),
                float(smoking_status)
            ]

            # Make a prediction
            stroke_prediction = stroke_model.predict([input_data])

            # Convert the prediction to an integer
            stroke_prediction_value = int(stroke_prediction[0])

            # Use the integer directly for comparison
            if stroke_prediction_value == 1:
                stroke_diagnosis = 'The patient is likely to have a stroke.'
            else:
                stroke_diagnosis = 'The patient is not likely to have a stroke.'

        except (TypeError, ValueError):  # TypeError: a field left empty
            stroke_diagnosis = 'Please enter valid numeric values for all fields.'

        st.success(stroke_diagnosis)  