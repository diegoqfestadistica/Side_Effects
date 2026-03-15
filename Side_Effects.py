# =========================
# Importacion e instalacion de librerias
# =========================
!pip install -q kaggle prince adjustText

import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.spatial.distance import cdist

import matplotlib
import matplotlib.pyplot as plt
from adjustText import adjust_text

import kagglehub
import prince

import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.manifold import TSNE
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")


# =========================
# Versiones de librerías
# =========================
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Sklearn:", sklearn.__version__)

# =========================
# Descarga del dataset
# =========================
path = kagglehub.dataset_download("palakjain9/1000-drugs-and-side-effects")

print("Dataset path:", path)

!mv /root/.cache/kagglehub/datasets/palakjain9/1000-drugs-and-side-effects/versions/1/real_drug_dataset.csv /content/real_drug_dataset

# =========================
# Cargar datos
# =========================
df = pd.read_csv("real_drug_dataset/real_drug_dataset.csv")

df.head()

# =========================
# Estadística descriptiva
# =========================
df.describe().round(2)

df.groupby("Side_Effects")["Side_Effects"].count()

# =========================
# Gráfico de distribución
# =========================
counts = df["Side_Effects"].value_counts()
percentages = counts / counts.sum() * 100

plt.figure(figsize=(12,5))

ax = counts.plot(kind="bar")

plt.title("Distribution of Side Effects")
plt.ylabel("Frequency")
plt.xlabel("Side Effects")

plt.xticks(rotation=45, ha="right")

for i,(count,perc) in enumerate(zip(counts,percentages)):
    ax.text(i,count,f"{perc:.1f}%",ha="center")

plt.tight_layout()
plt.savefig("side_effects_distribution.jpg",dpi=300)
plt.show()

# =========================
# Tabla de frecuencias
# =========================
def frequency_table(data,var):

    tabla = data[var].value_counts().reset_index()
    tabla.columns = ["Valor","fi"]

    total = tabla["fi"].sum()

    tabla["hi"] = tabla["fi"]/total
    tabla["Fi"] = tabla["fi"].cumsum()

    return tabla

print(frequency_table(df,"Gender"))
print(frequency_table(df,"Condition"))

# =========================
# Matriz de correlación
# =========================
vars = ["Age","Dosage_mg","Treatment_Duration_days","Improvement_Score"]

corr = df[vars].corr()

plt.figure(figsize=(6,5))
plt.imshow(corr,vmin=-1,vmax=1,cmap="rainbow")
plt.colorbar()

plt.xticks(range(len(vars)),vars,rotation=45)
plt.yticks(range(len(vars)),vars)

for i in range(len(vars)):
    for j in range(len(vars)):
        plt.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center")

plt.title("Correlation Matrix")

plt.tight_layout()
plt.savefig("Cor_Matrix.jpg",dpi=300)

plt.show()

# =========================
# Chi-cuadrado
# =========================
for var in ["Condition","Drug_Name"]:

    print("Relacion:",var,"- Side Effects")

    chi2,p,dof,_ = stats.chi2_contingency(
        pd.crosstab(df[var],df["Side_Effects"])
    )

    print("Chi-square:",round(chi2,2))
    print("dof:",dof)
    print("p-value:",p)
    print()

# =========================
# Correspondence Analysis
# =========================
tabla = pd.crosstab(df["Condition"],df["Side_Effects"])

ca = prince.CA(n_components=2,random_state=42)

ca = ca.fit(tabla)

row_coords = ca.row_coordinates(tabla)
col_coords = ca.column_coordinates(tabla)

# =========================
# Distancias
# =========================
dist_matrix = pd.DataFrame(
    cdist(row_coords.values,col_coords.values),
    index=tabla.index,
    columns=tabla.columns
)

print(dist_matrix)

# =========================
# Gráfico CA
# =========================
plt.figure(figsize=(14,10))

plt.scatter(row_coords[0],row_coords[1],color="blue",label="Condition")

for i,txt in enumerate(tabla.index):

    x = row_coords.iloc[i,0]
    y = row_coords.iloc[i,1]

    plt.annotate(
        txt,
        (x,y),
        xytext=(x+0.25,y+0.25),
        arrowprops=dict(arrowstyle="-",color="gray")
    )

plt.scatter(col_coords[0],col_coords[1],color="red",label="Side Effects")

for i,txt in enumerate(tabla.columns):

    x = col_coords.iloc[i,0]
    y = col_coords.iloc[i,1]

    plt.annotate(
        txt,
        (x,y),
        xytext=(x+0.25,y+0.25),
        arrowprops=dict(arrowstyle="-",color="gray")
    )

plt.axhline(0,color="gray")
plt.axvline(0,color="gray")

plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")

plt.title("Correspondence Analysis")

plt.legend()

plt.savefig("correspondence_analysis.png",dpi=600)

plt.show()


# ==============================
# CORRESPONDENCE ANALYSIS PLOT
# ==============================


plt.figure(figsize=(14,10))

texts = []
target_x = []
target_y = []

# Conditions
plt.scatter(row_coords[0], row_coords[1], color="blue", s=80, label="Condition")

for txt, (x, y) in zip(tabla.index, row_coords.values):
    t = plt.text(x+0.05, y+0.05, txt, fontsize=14, color="blue")
    texts.append(t)
    target_x.append(x)
    target_y.append(y)

# Side Effects
plt.scatter(col_coords[0], col_coords[1], color="red", s=60, label="Side Effects")

for txt, (x, y) in zip(tabla.columns, col_coords.values):

    dx, dy = np.random.uniform(-0.5,0.5,2)

    t = plt.text(x+dx, y+dy, txt, fontsize=15, color="red")

    texts.append(t)
    target_x.append(x)
    target_y.append(y)

plt.axhline(0, color="gray")
plt.axvline(0, color="gray")

plt.xlabel("Dimension 1", fontsize=17)
plt.ylabel("Dimension 2", fontsize=17)

plt.xlim(-3.5,3.5)
plt.ylim(-3,3)

plt.title("Correspondence Analysis: Condition vs Side Effects", fontsize=17)

adjust_text(
    texts,
    target_x=target_x,
    target_y=target_y,
    expand_text=(1.5,1.5),
    expand_points=(2,2),
    force_text=3,
    force_points=2,
    lim=2000,
    arrowprops=dict(arrowstyle="-", color="gray", lw=0.5)
)

plt.legend(fontsize=15)

plt.savefig("correspondence_analysis.png", dpi=600, bbox_inches="tight")

plt.show()


# ==============================
# PREPROCESAMIENTO DE DATOS
# ==============================

X = df.drop(columns=['Side_Effects','Patient_ID'])
y = df['Side_Effects']

cat_features = ['Gender','Condition','Drug_Name']
num_features = ['Age','Dosage_mg','Treatment_Duration_days','Improvement_Score']

le = LabelEncoder()
y_encoded = le.fit_transform(y)

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),cat_features),
    ('num','passthrough',num_features)
])

pipeline = Pipeline([
    ('prep',preprocessor),
    ('scaler',StandardScaler())
])

X_enc = pipeline.fit_transform(X)


# ==============================
# PCA VISUALIZATION
# ==============================

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_enc)

plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=y_encoded,
    cmap='tab10',
    alpha=0.6
)

plt.xlabel("PC1")
plt.ylabel("PC2")

plt.title("PCA for Multiclass exploration")

plt.savefig('PCA.jpg', dpi=300, bbox_inches='tight')

plt.show()


# ==============================
# TSNE VISUALIZATION
# ==============================

tsne = TSNE(
    n_components=2,
    perplexity=min(30,(X_enc.shape[0]-1)//3),
    learning_rate=200,
    max_iter=1000,
    random_state=42,
    init='pca'
)

X_tsne = tsne.fit_transform(X_enc)

plt.figure(figsize=(8,6))

plt.scatter(
    X_tsne[:,0],
    X_tsne[:,1],
    c=y_encoded,
    cmap='tab10',
    alpha=0.6
)

plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")

plt.title("t-SNE for Multiclass exploration")

plt.savefig('TSNE.jpg', dpi=300, bbox_inches='tight')

plt.show()



# =========================================
# PREPROCESAMIENTO (DEFINIR UNA SOLA VEZ)
# =========================================

X = df.drop(columns=['Side_Effects','Patient_ID'])
y = df['Side_Effects']

cat_features = ['Gender','Condition','Drug_Name']
num_features = ['Age','Dosage_mg','Treatment_Duration_days','Improvement_Score']

le = LabelEncoder()
y_encoded = le.fit_transform(y)

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(drop='first',handle_unknown='ignore'),cat_features),
    ('num','passthrough',num_features)
])

X_train,X_test,y_train,y_test = train_test_split(
    X,y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


# =========================================
# MODELOS
# =========================================

models = {

'RandomForest':RandomForestClassifier(random_state=42),

'DecisionTree':DecisionTreeClassifier(random_state=42),

'SVC':SVC(probability=True),

'KNN':KNeighborsClassifier(),

'XGBoost':XGBClassifier(objective='multi:softprob',eval_metric='mlogloss'),

'LightGBM':LGBMClassifier(),

'CatBoost':CatBoostClassifier(verbose=0),

'GradientBoosting':GradientBoostingClassifier()

}


# =========================================
# HIPERPARÁMETROS
# =========================================

param_grids = {

'RandomForest':{
'model__n_estimators':[100,200],
'model__max_depth':[None,10,20]
},

'DecisionTree':{
'model__max_depth':[None,10,20],
'model__criterion':['gini','entropy']
},

'SVC':{
'model__C':[0.1,1,10],
'model__gamma':['auto']
},

'KNN':{
'model__n_neighbors':[3,5,7,9],
'model__metric':['euclidean','manhattan']
},

'XGBoost':{
'model__n_estimators':[100,200],
'model__max_depth':[3,5],
'model__learning_rate':[0.05,0.1]
},

'LightGBM':{
'model__n_estimators':[100,200],
'model__learning_rate':[0.05,0.1]
},

'CatBoost':{
'model__iterations':[200,400],
'model__depth':[4,6]
},

'GradientBoosting':{
'model__n_estimators':[100,200],
'model__learning_rate':[0.05,0.1]
}

}


# =========================================
# GRID SEARCH
# =========================================

best_models={}
summary=[]

for name,model in models.items():

    pipe=Pipeline([
        ('preprocess',preprocessor),
        ('model',model)
    ])

    grid=GridSearchCV(
        pipe,
        param_grids[name],
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    grid.fit(X_train,y_train)

    best_models[name]=grid.best_estimator_

    print("\n",name)
    print("Best params:",grid.best_params_)
    print("CV accuracy:",grid.best_score_)

    summary.append({
        "Model":name,
        "CV_accuracy":grid.best_score_
    })

df_cv_accuracy=pd.DataFrame(summary)
print(df_cv_accuracy)


# =========================================
# CALIBRACIÓN DE PROBABILIDADES
# =========================================

calibrated_models={}

for name,model in best_models.items():

    if name in ['SVC','KNN']:

        calibrated=CalibratedClassifierCV(
            model,
            method='sigmoid',
            cv=5
        )

        calibrated.fit(X_train,y_train)

        calibrated_models[name]=calibrated

    else:

        calibrated_models[name]=model


# =========================================
# TOP-K PREDICTIONS
# =========================================

def top_k_accuracy(model,X,y_true,k=3):

    probs=model.predict_proba(X)
    correct=0

    for i in range(len(X)):

        top_idx=np.argsort(probs[i])[::-1][:k]
        labels=le.inverse_transform(top_idx)

        if y.iloc[i] in labels:
            correct+=1

    return correct


for name,model in calibrated_models.items():

    top3=top_k_accuracy(model,X,y,3)
    top5=top_k_accuracy(model,X,y,5)

    print(f"{name}  Top3:{top3}   Top5:{top5}")