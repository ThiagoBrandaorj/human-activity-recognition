# Human Activity Recognition (HAR) 🏃

Repository for a notebook from a Machine Learning class (IBMEC).

Projeto de classificação multiclasse (6 classes) que identifica **qual atividade física uma pessoa está realizando** (andar, subir/descer escadas, sentar, ficar em pé, deitar) a partir de dados brutos de acelerômetro e giroscópio de smartphone, usando o dataset [Human Activity Recognition Using Smartphones (UCI)](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

O grande desafio do projeto é a **altíssima dimensionalidade**: 561 variáveis (features extraídas dos sinais dos sensores) para apenas 6 classes-alvo, o que exige comparar diferentes estratégias de redução de dimensionalidade antes da modelagem.

## Arquivo

### `Cópia_de_04_Classificação_de_Atividades_Humanas.ipynb`

Notebook único, organizado em torno de uma comparação sistemática entre **3 estratégias de redução de dimensionalidade** e **5 algoritmos de classificação**:

**1. EDA (simplificada)**
- Carregamento dos dados via Google Drive (dataset já vem pré-dividido em treino/teste, sem duplicatas, sem valores ausentes e já escalonado — por isso a EDA/pré-processamento tradicional é dispensada).
- Confirmação da alta dimensionalidade (561 variáveis) como principal desafio do problema.
- Verificação da distribuição das 6 classes-alvo (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) em treino e teste.

**2. Estratégias de redução de dimensionalidade**

- **K-Means sobre as features (transposta)**: em vez de agrupar registros, o K-Means é aplicado sobre as *colunas* (cada feature vira uma "amostra" para o algoritmo), agrupando as 561 variáveis originais em **70 clusters** (valor sugerido pela referência [1]). Os centroides de cada cluster viram o novo conjunto reduzido de features.
- **PCA**: número de componentes escolhido para explicar 95% da variância dos dados, resultando em **67 componentes principais**.
- **Dados originais** (sem redução): usado como baseline de comparação.

**3. Modelagem**

Para cada uma das 3 estratégias acima (K-Means, PCA, dados originais), os mesmos 5 modelos são treinados e avaliados (acurácia + classification report, em treino e teste):

- **Naive Bayes** (Gaussian)
- **Random Forest**
- **Regressão Softmax** (Logistic Regression multiclasse)
- **SVM** (kernel RBF)
- **XGBoost**

Isso totaliza **15 combinações modelo × técnica de redução**, permitindo comparar não só qual modelo performa melhor, mas também o trade-off entre reduzir dimensionalidade (menos custo computacional) e manter performance preditiva.

**4. Comparação final**
- Gráficos de barras comparativos (acurácia por modelo, separados por técnica de redução: original, K-Means e PCA), em treino e teste lado a lado.
- Observação notável: a classe `LAYING` apresenta métricas muito boas em praticamente todos os modelos e técnicas — o notebook levanta essa questão para investigação futura (provavelmente por ser a atividade com sinais de sensor mais distintos das demais).

## Dataset

- **Fonte**: [UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- **Variáveis**: 561 features numéricas extraídas de sinais de acelerômetro e giroscópio
- **Classes-alvo** (6, sem agregação permitida): `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`
- Dataset já vem oficialmente dividido em treino e teste

## Como rodar

Desenvolvido no Google Colab, com os dados montados via Google Drive (`UCI HAR Dataset` na pasta raiz do Drive). Principais dependências:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn shap xgboost
```

## Referências

1. Ismi, Dewi Pramudi et al. "K-means clustering based filter feature selection on high dimensional data." *International Journal of Advances in Intelligent Informatics* 2 (2016): 38-45.

## Principais aprendizados

- Redução de dimensionalidade não é só sobre PCA — aplicar K-Means sobre as *features* (em vez dos registros) é uma técnica menos comum, mas válida, de seleção/agrupamento de variáveis em problemas de altíssima dimensionalidade.
- Comparar sistematicamente múltiplos modelos contra múltiplas técnicas de redução (em vez de fixar uma combinação) dá uma visão muito mais completa do trade-off entre custo computacional e performance.
- Investigar por que uma classe específica performa desproporcionalmente bem em todos os cenários é um passo importante de validação — pode indicar tanto uma característica genuína dos dados quanto um possível vazamento de informação.
