from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import N_SPLITS, RANDOM_STATE
from src.features import build_preprocessor

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# (nombre, estimador, necesita escalado). Los modelos de distancia o lineales necesitan escalado;
# los de árboles no, porque solo comparan valores con umbrales.
MODEL_SPECS = [
    ("Dummy (most_frequent)", DummyClassifier(strategy="most_frequent"), False),
    ("Dummy (stratified)", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE), False),
    ("Logistic Regression", LogisticRegression(max_iter=2000), True),
    ("Decision Tree", DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE), False),
    ("Random Forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE), False),
    ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=RANDOM_STATE), False),
    ("KNN (k=25)", KNeighborsClassifier(n_neighbors=25), True),
    ("SVM (RBF)", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE), True),
]


def make_pipeline(estimator, feature_set: str, scale: bool) -> Pipeline:
    """Preprocesamiento de Fase 2 + clasificador: todo se ajusta solo con los datos de entrenamiento de cada fold."""
    return Pipeline(steps=[("prep", build_preprocessor(feature_set, scale_numeric=scale)), ("clf", estimator)])


def group_cv():
    """CV estratificada y agrupada por name_clean: una cadena (p. ej. McDonald's) nunca está en train y validación a la vez."""
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def plain_cv():
    """CV estratificada sin agrupar; solo para medir cuánto inflan las métricas las cadenas repetidas."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
