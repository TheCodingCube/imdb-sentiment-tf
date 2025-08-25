import tensorflow as tf
from data import load_datasets, create_vectorizer
from model import build_model

EPOCHS = 5
BATCH_SIZE = 64
MODEL_PATH = "../saved_models/imdb_sentiment"

def main():
    train_ds, test_ds, ds_info = load_datasets()
    encoder = create_vectorizer(train_ds)

    model = build_model(encoder)

    history = model.fit(
        train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE),
        validation_data=test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE),
        epochs=EPOCHS,
        callbacks=[tf.keras.callbacks.TensorBoard(log_dir="./logs")]
    )

    loss, acc = model.evaluate(test_ds.batch(BATCH_SIZE))
    print(f"Test Accuracy: {acc:.3f}")

    model.save(MODEL_PATH)

if __name__ == "__main__":
    main()
