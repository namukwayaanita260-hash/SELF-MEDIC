import pandas as pd
import numpy as np
import streamlit as stream
from sklearn.tree import DecisionTreeClassifier

# -----------------------------------------------------------------------------
# 1. MOCK DATASET SETUP
# -----------------------------------------------------------------------------
# We create a sample dataset mapping symptom patterns to potential conditions.
# 1 = Present, 0 = Absent

data = {
    'fever':        [1, 0, 1, 0, 0, 1, 0, 0],
    'cough':        [1, 0, 1, 0, 0, 0, 0, 0],
    'headache':     [1, 1, 0, 0, 1, 1, 0, 0],
    'sore_throat':  [1, 0, 0, 0, 0, 0, 0, 0],
    'runny_nose':   [0, 0, 1, 0, 0, 0, 0, 0],
    'muscle_ache':  [1, 0, 0, 0, 1, 0, 0, 0],
    'heartburn':    [0, 0, 0, 1, 0, 0, 0, 0],
    'acid_reflux':  [0, 0, 0, 1, 0, 0, 0, 0],
    'nausea':       [0, 0, 0, 1, 1, 0, 1, 0],
    'vomiting':     [0, 0, 0, 0, 1, 0, 1, 0],
    'diarrhea':     [0, 0, 0, 0, 1, 0, 0, 0],
    'stomach_cramp':[0, 0, 0, 0, 1, 0, 0, 0],
    'sneezing':     [0, 0, 0, 0, 0, 1, 0, 0],
    'itchy_eyes':   [0, 0, 0, 0, 0, 1, 0, 0],
    'rash':         [0, 0, 0, 0, 0, 0, 0, 1],
    'itching':      [0, 0, 0, 0, 0, 0, 0, 1],
    # Target Target labels
    'Condition': [
        'Influenza (Flu)', 'Tension Headache', 'Common Cold', 'GERD / Acid Reflux',
        'Gastroenteritis (Stomach Flu)', 'Allergic Rhinitis (Allergies)', 
        'Mild Food Poisoning', 'Mild Allergic Skin Reaction'
    ]
}

df = pd.DataFrame(data)
X = df.drop(columns=['Condition'])
y = df['Condition']

# Train a simple Decision Tree Classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# -----------------------------------------------------------------------------
# 2. MEDICATION & TREATMENT DATABASE
# -----------------------------------------------------------------------------
medication_db = {
    'Influenza (Flu)': {
        'Medications': ['Paracetamol (for pain/fever)', 'Ibuprofen', 'Decongestants'],
        'Advice': 'Rest, stay hydrated, and monitor your temperature. See a doctor if symptoms worsen.'
    },
    'Tension Headache': {
        'Medications': ['Acetaminophen (Paracetamol)', 'Ibuprofen', 'Aspirin'],
        'Advice': 'Rest in a quiet, dark room. Manage stress and stay hydrated.'
    },
    'Common Cold': {
        'Medications': ['Antihistamines', 'Decongestant nasal sprays', 'Cough syrups', 'Vitamin C'],
        'Advice': 'Drink plenty of warm fluids and get adequate rest.'
    },
    'GERD / Acid Reflux': {
        'Medications': ['Antacids (Tums, Mylanta)', 'H2 Blockers (Famotidine)', 'PPIs (Omeprazole)'],
        'Advice': 'Avoid spicy or fatty foods. Do not lie down immediately after eating.'
    },
    'Gastroenteritis (Stomach Flu)': {
        'Medications': ['Oral Rehydration Salts (ORS)', 'Loperamide (only if advised by doctor)'],
        'Advice': 'Focus heavily on rehydration. Eat bland foods like crackers, rice, or toast.'
    },
    'Allergic Rhinitis (Allergies)': {
        'Medications': ['Cetirizine', 'Loratadine', 'Fluticasone nasal spray'],
        'Advice': 'Try to identify and avoid the allergen triggers (dust, pollen, pet dander).'
    },
    'Mild Food Poisoning': {
        'Medications': ['Oral Rehydration Salts (ORS)', 'Bismuth subsalicylate'],
        'Advice': 'Keep drinking fluids to prevent dehydration. Sip water slowly.'
    },
    'Mild Allergic Skin Reaction': {
        'Medications': ['Hydrocortisone cream (topical)', 'Calamine lotion', 'Oral Antihistamines'],
        'Advice': 'Avoid scratching the affected area. Wash with cool water and mild soap.'
    }
}

# -----------------------------------------------------------------------------
# 3. STREAMLIT USER INTERFACE
# -----------------------------------------------------------------------------
stream.set_page_config(page_title="Smart Health & Symptom Assistant", page_icon="🏥", layout="centered")

stream.title("🏥 Smart Health & Symptom Assistant")
stream.write("Select the symptoms you are currently experiencing to get a preliminary assessment and general over-the-counter suggestions.")

# Safety Disclaimer
stream.warning(
    "⚠️ **Disclaimer:** This application is for educational and informational purposes only. "
    "It does not provide medical diagnosis or professional treatment advice. "
    "Always consult a qualified healthcare provider or doctor for medical concerns."
)

stream.markdown("---")
stream.subheader("📋 Select Your Symptoms")

# Dynamic checkbox arrangement using columns
symptoms_list = list(X.columns)
user_inputs = {}

# Split the symptoms neatly into two columns
col1, col2 = stream.columns(2)
for i, symptom in enumerate(symptoms_list):
    display_name = symptom.replace('_', ' ').title()
    if i % 2 == 0:
        user_inputs[symptom] = col1.checkbox(display_name, value=False)
    else:
        user_inputs[symptom] = col2.checkbox(display_name, value=False)

stream.markdown("---")

# Predict button logic
if stream.button("Analyze Symptoms & Suggest Care", type="primary"):
    # Convert user selection into a vector matching the model features
    input_vector = [1 if user_inputs[sym] else 0 for sym in symptoms_list]
    
    # Check if the user didn't select any symptom
    if sum(input_vector) == 0:
        stream.info("Please select at least one symptom to run the analysis.")
    else:
        # Perform prediction
        prediction = model.predict([input_vector])[0]
        
        stream.success(f"### Possible Assessment: **{prediction}**")
        
        # Fetch treatment suggestions
        care_info = medication_db.get(prediction, None)
        
        if care_info:
            stream.subheader("💊 Suggested General Over-The-Counter Options:")
            for med in care_info['Medications']:
                stream.write(f"- {med}")
                
            stream.subheader("ℹ️ General Self-Care Advice:")
            stream.info(care_info['Advice'])
        else:
            stream.write("No specific baseline suggestions found. Please speak to a pharmacist or clinician.")