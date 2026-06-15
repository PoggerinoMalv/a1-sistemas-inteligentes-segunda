import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from pickle import dump

tinto = pd.read_csv('winequality-red.csv', sep=';')
branco = pd.read_csv('winequality-white.csv', sep=';')

tinto['tipo'] = 0
branco['tipo'] = 1

dados = pd.concat([tinto, branco], ignore_index=True)

x = dados.drop(columns=['quality'])
y = dados['quality']

preprocessador = ColumnTransformer([
    ('num', StandardScaler(), x.columns)
])

x_processed = preprocessador.fit_transform(x)

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

def treinar_modelo(modelo, grid, nome):

    search = RandomizedSearchCV(
        modelo,
        grid,
        n_iter=10,
        cv=cv,
        scoring='f1_weighted',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    search.fit(x_processed, y)
    return search

tree = DecisionTreeClassifier(random_state=42)

tree_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

tree_search = treinar_modelo(tree, tree_grid, "Decision Tree")

knn = KNeighborsClassifier()

knn_grid = {
    'n_neighbors': [3, 5, 7, 9, 11],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

knn_search = treinar_modelo(knn, knn_grid, "KNN")

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

rf_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'max_features': ['sqrt', 'log2']
}

rf_search = treinar_modelo(rf, rf_grid, "Random Forest")

resultados = {
    'Decision Tree': tree_search.best_score_,
    'KNN': knn_search.best_score_,
    'Random Forest': rf_search.best_score_
}

buscas = {
    'Decision Tree': tree_search,
    'KNN': knn_search,
    'Random Forest': rf_search
}

melhor_modelo = max(resultados, key=resultados.get)
melhor_pipeline = buscas[melhor_modelo].best_estimator_

print("\nMelhor modelo:", melhor_modelo)
print("Score:", resultados[melhor_modelo])
print("Params:", buscas[melhor_modelo].best_params_)

pred = melhor_pipeline.predict(x_processed)

print("\nAcurácia global:", accuracy_score(y, pred))

cm = confusion_matrix(y, pred)

ConfusionMatrixDisplay.from_predictions(y, pred, cmap='Blues')
plt.show()

classes = np.unique(y)

print("\nF1 por classe:")

for i, c in enumerate(classes):
    tp = cm[i, i]
    fp = cm[:, i].sum() - tp
    fn = cm[i, :].sum() - tp

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    print(f"Classe {c}: {f1:.4f}")

dump(melhor_pipeline, open('wine_model.pkl', 'wb'))

novo_vinho = pd.DataFrame({
    'fixed acidity':[7.4],
    'volatile acidity':[0.70],
    'citric acid':[0.00],
    'residual sugar':[1.9],
    'chlorides':[0.076],
    'free sulfur dioxide':[11],
    'total sulfur dioxide':[34],
    'density':[0.9978],
    'pH':[3.51],
    'sulphates':[0.56],
    'alcohol':[9.4],
    'tipo':[0]
})

novo_vinho_proc = preprocessador.transform(novo_vinho)

qualidade = melhor_pipeline.predict(novo_vinho_proc)

print("\nQualidade prevista:", qualidade[0])