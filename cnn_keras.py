import tensorflow as tf
from tensorflow.keras import layers, models
import os

class FashionMNISTDataKeras:
    def __init__(self, batch_size=128, validation_split=0.1, seed=42):
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.seed = seed

    def get_datasets(self):
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0
        x_train = x_train[..., None]
        x_test = x_test[..., None]
        dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
        dataset = dataset.shuffle(10000, seed=self.seed)
        val_size = int(len(x_train) * self.validation_split)
        val_ds = dataset.take(val_size).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        train_ds = dataset.skip(val_size).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        return train_ds, val_ds, test_ds

class KerasFashionCNN(tf.keras.Model):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = layers.Conv2D(32, 3, padding='same', activation='relu')
        self.bn1 = layers.BatchNormalization()
        self.pool1 = layers.MaxPool2D(2)
        self.conv2 = layers.Conv2D(64, 3, padding='same', activation='relu')
        self.bn2 = layers.BatchNormalization()
        self.pool2 = layers.MaxPool2D(2)
        self.flatten = layers.Flatten()
        self.fc1 = layers.Dense(128, activation='relu')
        self.dropout = layers.Dropout(0.4)
        self.out = layers.Dense(num_classes, activation='softmax')

    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.dropout(x, training=training)
        return self.out(x)

class KerasTrainer:
    def __init__(self, model, train_ds, val_ds, test_ds, lr=1e-3, epochs=10, save_dir="keras_checkpoint"):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.lr = lr
        self.epochs = epochs
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def compile(self):
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"]
        )

    def fit(self):
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(self.save_dir, "best_weights.h5"),
                save_best_only=True,
                monitor="val_accuracy",
                mode="max",
                save_weights_only=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
        ]
        history = self.model.fit(
            self.train_ds,
            epochs=self.epochs,
            validation_data=self.val_ds,
            callbacks=callbacks
        )
        return history

    def evaluate(self):
        res = self.model.evaluate(self.test_ds)
        print("Test loss, Test accuracy:", res)

    def save(self, name="final_weights.h5"):
        path = os.path.join(self.save_dir, name)
        self.model.save_weights(path)
        print("Saved weights to", path)

if __name__ == "__main__":
    data = FashionMNISTDataKeras(batch_size=128)
    train_ds, val_ds, test_ds = data.get_datasets()
    model = KerasFashionCNN(num_classes=10)
    trainer = KerasTrainer(model, train_ds, val_ds, test_ds, lr=1e-3, epochs=8)
    trainer.compile()
    trainer.fit()
    trainer.evaluate()
    trainer.save()
