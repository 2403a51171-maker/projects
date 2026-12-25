import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import os

# Ensure dataset folder exists
os.makedirs("dataset", exist_ok=True)

# 1. Load MNIST dataset
def load_dataset():
    ds_train = tfds.load('mnist', split='train', as_supervised=True)
    ds_test = tfds.load('mnist', split='test', as_supervised=True)
    return ds_train, ds_test

# 2. Preprocess: resize to 75x75, normalize, add bounding boxes
def preprocess(image, label):
    image = tf.image.resize(image, [75, 75])
    image = tf.cast(image, tf.float32) / 255.0

    xmin = tf.random.uniform([], 0, 47, dtype=tf.int32)
    ymin = tf.random.uniform([], 0, 47, dtype=tf.int32)
    xmax = xmin + 28
    ymax = ymin + 28
    bbox = tf.stack([xmin, ymin, xmax, ymax])

    return image, {"class": label, "bbox": tf.cast(bbox, tf.float32)}

# 3. Prepare datasets
ds_train, ds_test = load_dataset()
train_ds = ds_train.map(preprocess).batch(64).shuffle(1000)
test_ds = ds_test.map(preprocess).batch(64)

# 4. Data Augmentation layers
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.1, 0.1)
])

# 5. Build CNN model with augmentation
inputs = tf.keras.Input(shape=(75,75,1))
x = data_augmentation(inputs)   # Apply augmentation
x = tf.keras.layers.Conv2D(32,3,activation='relu')(x)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Conv2D(64,3,activation='relu')(x)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(128,activation='relu')(x)

class_out = tf.keras.layers.Dense(10,activation='softmax',name="class")(x)
bbox_out = tf.keras.layers.Dense(4,name="bbox")(x)

model = tf.keras.Model(inputs=inputs, outputs=[class_out, bbox_out])

# 6. Compile
model.compile(
    optimizer='adam',
    loss={'class':'sparse_categorical_crossentropy','bbox':'mse'},
    metrics={'class':'accuracy'}
)

# 7. Train (20 epochs like sir)
history = model.fit(train_ds, epochs=20, validation_data=test_ds)

# 8. Evaluate
loss, class_loss, bbox_loss, class_acc = model.evaluate(test_ds)
print(f"Classification Accuracy: {class_acc:.4f}")
print(f"Bounding Box Loss: {bbox_loss:.4f}")

# 9. Plot Metrics
def plot_metrics(metric_key, title):
    plt.plot(history.history[metric_key], label='train')
    plt.plot(history.history['val_'+metric_key], label='val')
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel(metric_key)
    plt.legend()
    plt.show()

plot_metrics("class_accuracy", "Classification Accuracy")
plot_metrics("class_loss", "Classification Loss")
plot_metrics("bbox_loss", "Bounding Box MSE")

# 10. IoU Calculation
def calculate_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    iou = interArea / float(box1Area + box2Area - interArea + 1e-6)
    return iou

# 11. Visualization with IoU
for images, labels in test_ds.take(1):
    preds_class, preds_bbox = model.predict(images)

    plt.figure(figsize=(12,4))
    for i in range(3):  # show 3 samples
        plt.subplot(1,3,i+1)
        plt.imshow(images[i].numpy().squeeze(), cmap='gray')

        gt_box = labels["bbox"][i].numpy()
        pred_box = preds_bbox[i]
        iou_value = calculate_iou(gt_box, pred_box)

        # Ground truth box
        rect = plt.Rectangle((gt_box[0], gt_box[1]), gt_box[2]-gt_box[0], gt_box[3]-gt_box[1],
                             linewidth=2, edgecolor='g', facecolor='none')
        plt.gca().add_patch(rect)

        # Predicted box
        rect2 = plt.Rectangle((pred_box[0], pred_box[1]), pred_box[2]-pred_box[0], pred_box[3]-pred_box[1],
                              linewidth=2, edgecolor='r', facecolor='none')
        plt.gca().add_patch(rect2)

        plt.title(f"Digit: {np.argmax(preds_class[i])}\nIoU={iou_value:.2f}")
    plt.show()


