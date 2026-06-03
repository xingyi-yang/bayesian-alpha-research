import numpy as np
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV


def train_ridge(x_train, y_train):
    alphas_to_test = np.logspace(-4, 4, 80)

    model = RidgeCV(alphas=alphas_to_test, cv=5)
    model.fit(x_train, y_train)

    print(f"Best Ridge Alpha: {model.alpha_}")
    return model


def train_lasso_optimized(x_train, y_train):
    alphas_to_test = np.logspace(-7, -3, 50)

    model = LassoCV(
        alphas=alphas_to_test,
        cv=5,
        max_iter=10000,
    )
    model.fit(x_train, y_train)

    print(f"Best Lasso Alpha: {model.alpha_}")
    return model


def train_elastic_net(x_train, y_train):
    alphas_to_test = np.logspace(-7, -3, 50)

    model = ElasticNetCV(
        alphas=alphas_to_test,
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        cv=5,
        max_iter=10000,
    )
    model.fit(x_train, y_train)

    print(f"Best ElasticNet Alpha: {model.alpha_}")
    print(f"Best ElasticNet L1 Ratio: {model.l1_ratio_}")
    return model
