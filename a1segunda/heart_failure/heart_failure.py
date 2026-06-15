import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
# RandomForestClassifier, por quê?
# Funciona bem com dados numéricos e binários.
# É muito bom para bases pequenas.
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

df = pd.read_csv("heart_failure_clinical_records_dataset.csv")

x = df.drop("DEATH_EVENT", axis=1)
y = df["DEATH_EVENT"]

colunas_numericas = [
    'age',
    'creatinine_phosphokinase',
    'ejection_fraction',
    'platelets',
    'serum_creatinine',
    'serum_sodium',
    'time'
]

colunas_binarias = [
    'anaemia',
    'diabetes',
    'high_blood_pressure',
    'sex',
    'smoking'
]

preprocessador = ColumnTransformer(
    transformers = [
        ('num', StandardScaler(), colunas_numericas),
        ('bin', 'passthrough', colunas_binarias)
    ]
)

modelo = Pipeline([
    ('prep', preprocessador),
    ('rf', RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    modelo,
    x,
    y,
    cv = cv,
    scoring='accuracy'
)

print("\nAcurácia: ")

for i, score in enumerate(scores, start=1):
    print(f'Fold {i}: {score:.4f}')

print('\nAcurácia média: ')
print(scores.mean())

print('\nDesvio padrão: ')
print(scores.std())

modelo.fit(x, y)

# Inferência de novo paciente desconhecido:

novo_paciente = pd.DataFrame({
    'age':[65],
    'anaemia':[1],
    'creatinine_phosphokinase':[582],
    'diabetes':[0],
    'ejection_fraction':[25],
    'high_blood_pressure':[1],
    'platelets':[265000],
    'serum_creatinine':[1.9],
    'serum_sodium':[130],
    'sex':[1],
    'smoking':[0],
    'time':[50]
})

classe = modelo.predict(novo_paciente)

print('\nClasse prevista: ')
print(classe[0])

probabilidades = modelo.predict_proba(novo_paciente)

print('\nProbabilidades: ')
print(probabilidades)
