import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

def predict(model_path, img_path):
    model = tf.keras.models.load_model(model_path)
    img = image.load_img(img_path, target_size=(48, 48))
    x = image.img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    pred = model.predict(x)
    return np.argmax(pred)

if __name__ == "__main__":
    model_path = "models/traffic_sign_cnn.h5"
    img_path = input("Enter image path: ")
    print("Predicted class:", predict(model_path, img_path))
