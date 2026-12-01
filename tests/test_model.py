from model import train_model


def test_model_accuracy():
    model, accuracy, X_test = train_model()

    assert accuracy >= 0.90


def test_model_prediction():
    model, accuracy, X_test = train_model()

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)


def test_prediction_classes():
    model, accuracy, X_test = train_model()

    predictions = model.predict(X_test)

    assert all(p in [0, 1, 2] for p in predictions)
