import tensorflow as tf
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

model = load_model("models/pcos_cnn_model.h5")

test_datagen = ImageDataGenerator(rescale=1./255)
test_dir = os.path.join("dataset", "test")

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

scores = model.evaluate(test_generator)
print("\nTest accuracy: {:.2f}%".format(scores[1] * 100))
print("Test loss: {:.4f}".format(scores[0]))

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

predictions = model.predict(test_generator)
predicted_classes = (predictions > 0.5).astype(int)
true_classes = test_generator.classes

print("\nDetailed Classification Report:")
print(classification_report(true_classes, predicted_classes))

print("\nConfusion Matrix:")
print(confusion_matrix(true_classes, predicted_classes))
