import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

# 1. Dataset Path
base_dir = r"C:\Users\tejum\OneDrive\Desktop\landmark_detection_project\dataset"

# 2. Data Augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

train_gen = datagen.flow_from_directory(
    base_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    base_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)

# 3. VGG19 + Fine-Tuning
base_model = VGG19(weights="imagenet", include_top=False, input_shape=(224,224,3))
for layer in base_model.layers[:-4]:
    layer.trainable = False
for layer in base_model.layers[-4:]:
    layer.trainable = True

x = Flatten()(base_model.output)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(train_gen.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# 4. Compile
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# 5. Train (30 epochs)
history = model.fit(train_gen, validation_data=val_gen, epochs=30)

# 6. Evaluate
val_loss, val_acc = model.evaluate(val_gen)
print(f"✅ Validation Accuracy: {val_acc:.2f}")

# 7. Save Model
model.save("landmark_detection_model.keras")

# 8. Helper Functions (sir style outputs)
def decode_label(lbl_id):
    return list(train_gen.class_indices.keys())[lbl_id]

def get_sample_count(lbl_id):
    class_name = decode_label(lbl_id)
    folder_path = os.path.join(base_dir, class_name)
    return len(os.listdir(folder_path))

# 9. Confusion Matrix
y_true, y_pred = [], []
for i in range(len(val_gen)):
    X, y = val_gen[i]
    preds = model.predict(X)
    y_true.extend(np.argmax(y, axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=list(train_gen.class_indices.keys()),
            yticklabels=list(train_gen.class_indices.keys()))
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

# 10. Accuracy & Loss Graphs
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("Accuracy Graph")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Loss Graph")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# 11. Visualization (Correct Predictions Only)
imgs, labels = next(val_gen)
preds = model.predict(imgs)

for i in range(6):
    lbl_id = np.argmax(labels[i])
    pred_id = np.argmax(preds[i])
    if lbl_id == pred_id:  # ✅ Only correct predictions
        plt.imshow(imgs[i])
        plt.title(f"Label: {decode_label(lbl_id)} | Classified as: {decode_label(pred_id)} | nSamples in class: {get_sample_count(lbl_id)}")
        plt.axis("off")
        plt.show()

# 12. Metrics (Precision, Recall, F1)
print("📊 Classification Report:")
print(classification_report(y_true, y_pred, target_names=list(train_gen.class_indices.keys())))
