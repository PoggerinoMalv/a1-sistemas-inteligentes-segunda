import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.ensemble import RandomForestClassifier

dados = pd.read_csv('retail_black_friday_sales_100k.csv')

y_product = dados['product_category']
y_payment = dados['payment_method']
y_age = dados['age_group']

x = dados.drop(columns=[
    'transaction_id',
    'customer_id',
    'product_id',
    'purchase_date',
    'product_category',
    'payment_method',
    'age_group'
])

colunas_numericas = [
    'original_price',
    'discount_pct',
    'final_price',
    'quantity',
    'purchase_amount',
    'purchase_hour',
    'is_weekend',
    'is_black_friday'
]

colunas_categoricas = [
    'gender',
    'city',
    'customer_segment'
]

preprocessador = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), colunas_numericas),
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), colunas_categoricas)
    ]
)

x_processed = preprocessador.fit_transform(x)

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

def treinar_modelo(x, y):

    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )

    rf_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, None],
        'min_samples_split': [2, 5],
        'max_features': ['sqrt']
    }

    search = RandomizedSearchCV(
        rf,
        rf_grid,
        n_iter=5,          
        cv=cv,
        scoring='f1_weighted',
        n_jobs=-1,
        random_state=42
    )

    search.fit(x, y)
    return search

modelo_produto = treinar_modelo(x_processed, y_product)
modelo_pagamento = treinar_modelo(x_processed, y_payment)
modelo_idade = treinar_modelo(x_processed, y_age)

def avaliar_modelo(modelo, x, y, nome):

    predicoes = modelo.best_estimator_.predict(x)

    print(f'\n{"="*50}')
    print(nome)
    print(f'{"="*50}')

    print(f'Acurácia global: {accuracy_score(y, predicoes):.4f}')

    cm = confusion_matrix(y, predicoes)

    ConfusionMatrixDisplay.from_predictions(
        y,
        predicoes,
        cmap='Blues'
    )
    plt.show()

    classes = np.unique(y)

    print('\nMétricas por classe:')

    for i, c in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)

        sensibilidade = tp / (tp + fn) if (tp + fn) else 0
        especificidade = tn / (tn + fp) if (tn + fp) else 0
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = sensibilidade

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0
        )

        print(f'\nClasse {c}:')
        print(f'Sensibilidade: {sensibilidade:.4f}')
        print(f'Especificidade: {especificidade:.4f}')
        print(f'F1-score: {f1:.4f}')

avaliar_modelo(modelo_produto, x_processed, y_product, 'Categoria do produto')
avaliar_modelo(modelo_pagamento, x_processed, y_payment, 'Método de pagamento')
avaliar_modelo(modelo_idade, x_processed, y_age, 'Faixa etária')

nova_venda = x_processed[0].reshape(1, -1)

predicao_produto = modelo_produto.predict(nova_venda)
proba_produto = modelo_produto.predict_proba(nova_venda)

print(f'\nCategoria do produto: {predicao_produto[0]} | confiança: {max(proba_produto[0]):.4f}')

predicao_pagamento = modelo_pagamento.predict(nova_venda)
proba_pagamento = modelo_pagamento.predict_proba(nova_venda)

print(f'Método de pagamento: {predicao_pagamento[0]} | confiança: {max(proba_pagamento[0]):.4f}')

predicao_idade = modelo_idade.predict(nova_venda)
proba_idade = modelo_idade.predict_proba(nova_venda)

print(f'Faixa etária: {predicao_idade[0]} | confiança: {max(proba_idade[0]):.4f}')