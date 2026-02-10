import os
import tensorflow as tf
from mediapipe_model_maker import gesture_recognizer

data_path = "custom_dataset"
data = gesture_recognizer.Dataset.from_folder(
    dirname=data_path,
    hparams=gesture_recognizer.HandDataPreprocessingParams()
)


train_data, rest_data = data.split(0.8)
validation_data, test_data = rest_data.split(0.25)


hparams = gesture_recognizer.HParams(
    export_dir="exported_model",
    epochs=20, 
    batch_size=16,
    learning_rate=0.001
)
options = gesture_recognizer.GestureRecognizerOptions(hparams=hparams)

model = gesture_recognizer.GestureRecognizer.create(
    train_data=train_data,
    validation_data=validation_data,
    options=options
)
loss, acc = model.evaluate(test_data, batch_size=1)
print(f"Test Accuracy: {acc}")

model.export_model()