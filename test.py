import os
import random
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

img_width, img_height = 160, 160
cat_folder = "test/cats"
dog_folder = "test/dogs"

model1_path = "modelv1.keras"
model2_path = "modelv2.keras"

model1 = load_model(model1_path)
model2 = load_model(model2_path)
print("Models loaded (modelv1 & modelv2)")


def prepare_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_width, img_height), Image.Resampling.LANCZOS)
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0
    return img


cat_images = random.sample(os.listdir(cat_folder), 5)
dog_images = random.sample(os.listdir(dog_folder), 5)


def predict_with_models(image_path):
    img = prepare_image(image_path)
    result1 = model1.predict(img)[0][0]
    result2 = model2.predict(img)[0][0]
    label1 = "dog" if result1 >= 0.5 else "cat"
    label2 = "dog" if result2 >= 0.5 else "cat"
    return result1, label1, result2, label2


print("\nPredictions for 5 random cats:")
for filename in cat_images:
    path = os.path.join(cat_folder, filename)
    r1, l1, r2, l2 = predict_with_models(path)
    print(f"{filename}")
    print(f"  modelv1 → {l1} (P = {r1:.4f})")
    print(f"  modelv2 → {l2} (P = {r2:.4f})")


print("\nPredictions for 5 random dogs:")
for filename in dog_images:
    path = os.path.join(dog_folder, filename)
    r1, l1, r2, l2 = predict_with_models(path)
    print(f"{filename}")
    print(f"  modelv1 → {l1} (P = {r1:.4f})")
    print(f"  modelv2 → {l2} (P = {r2:.4f})")
