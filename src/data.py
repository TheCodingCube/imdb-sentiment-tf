import tensorflow_datasets as tfds
import tensorflow as tf

VOCAB_SIZE = 10000
SEQ_LEN = 200

def load_datasets():
    (train_ds, test_ds), ds_info = tfds.load(
        "imdb_reviews",
        split=["train", "test"],
        as_supervised=True,
        with_info=True
    )
    return train_ds, test_ds, ds_info

def create_vectorizer(train_ds):
    encoder = tf.keras.layers.TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=SEQ_LEN
    )
    train_text = train_ds.map(lambda x, y: x)
    encoder.adapt(train_text.batch(64))
    return encoder
