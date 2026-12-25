import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
# Use keras.utils for broader compatibility and to avoid import resolution issues
from tensorflow.keras.utils import load_img, img_to_array # type: ignore
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input # type: ignore
from tensorflow.keras.models import Model # type: ignore
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from tensorflow.keras.callbacks import EarlyStopping as EarlyStoppingCallback # type: ignore

# 1. Dataset Path
base_path = "dataset"

# 2. Extract image paths
image_paths = glob.glob(os.path.join(base_path, "**/*.jpg"), recursive=True) \
             + glob.glob(os.path.join(base_path, "**/*.jpeg"), recursive=True) \
             + glob.glob(os.path.join(base_path, "**/*.png"), recursive=True)

print("Total images found:", len(image_paths))
print("First 5 image paths:", image_paths[:5])

if len(image_paths) == 0:
    raise ValueError("❌ No images found in dataset folder. Please check:\n"
                     "1. Images are inside 'dataset' folder or subfolders\n"
                     "2. File extensions are .jpg/.jpeg/.png")

# 3. Labels from folder names
labels = [os.path.basename(os.path.dirname(path)) for path in image_paths]
print("Sample labels:", labels[:10])

# 4. Encode labels
le = LabelEncoder()
encoded_labels = le.fit_transform(labels)

# 5. Convert images to arrays
X = []
for path in image_paths:
    img = load_img(path, target_size=(224, 224))  # ResNet expects 224x224
    img_array = img_to_array(img)
    img_array = preprocess_input(img_array)
    X.append(img_array)

X = np.array(X)
y = np.array(encoded_labels)

print("Dataset shape:", X.shape, y.shape)

# 6. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Build ResNet50 Model
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)  # Dropout to reduce overfitting
predictions = Dense(len(le.classes_), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model layers
for layer in base_model.layers:
    layer.trainable = False

# 8. Compile Model
model.compile(optimizer=Adam(learning_rate=0.001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# 9. Train Model with EarlyStopping
early_stop = EarlyStoppingCallback(monitor="val_loss", patience=3, restore_best_weights=True)

history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                    epochs=10, batch_size=64, callbacks=[early_stop])

# 10. Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {acc*100:.2f}%")

# 11. Accuracy Graph
plt.figure(figsize=(8,6))
plt.plot(history.history['accuracy'], label='Training Accuracy', color='green')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='blue')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# 12. Loss Graph
plt.figure(figsize=(8,6))
plt.plot(history.history['loss'], label='Training Loss', color='orange')
plt.plot(history.history['val_loss'], label='Validation Loss', color='red')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# 13. Confusion Matrix
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# 14. Classification Report
print("📊 Classification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# 15. Single Image Prediction (clear face + true vs predicted)
sample_index = 0   # change index to test different images
sample_img = X_test[sample_index]
sample_label = y_test[sample_index]

pred = model.predict(sample_img.reshape(1,224,224,3))
pred_class = le.inverse_transform([np.argmax(pred)])[0]
true_class = le.inverse_transform([sample_label])[0]



# Reload original image path for clarity and display prediction
orig_path = image_paths[sample_index]
orig_img = load_img(orig_path, target_size=(224,224))

plt.figure(figsize=(4,4))
plt.imshow(orig_img)   # show original RGB image
plt.title(f"True: {true_class}\nPred: {pred_class}")
plt.axis("off")
plt.show()