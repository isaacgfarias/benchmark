import openml
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.impute import IterativeImputer


class ClinicalDataPipeline:
    @staticmethod
    def get_datasets(ids=[37, 1510, 1464, 1466, 2073]):
        datasets = {}
        for d_id in ids:
            dataset = openml.datasets.get_dataset(d_id)
            X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
            datasets[dataset.name] = (X, y)
        return datasets

    @staticmethod
    def preprocess(X, y, seed):
        # Imputação MICE
        imputer = IterativeImputer(random_state=seed)
        X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

        # Split Estratificado
        X_train, X_test, y_train, y_test = train_test_split(
            X_imputed, y, test_test_size=0.2, stratify=y, random_state=seed
        )

        # SMOTE para balanceamento
        sm = SMOTE(random_state=seed)
        X_res, y_res = sm.fit_resample(X_train, y_train)

        return X_res, X_test, y_res, y_test
