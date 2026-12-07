#Veri setinin içeri aktarılması ve preprocessing
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D
from tensorflow.keras.layers import Flatten,Dense,Dropout
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import classification_report

#mnist dataseti yükleme
(x_train,y_train),(x_test,y_test) = mnist.load_data()

class_labels = ["0","1","2","3","4","5","6","7","8","9"]
fig, axes = plt.subplots(1,6,figsize=(15 , 10))
"""
for i in range(6):
    axes[i].imshow(x_train[i],cmap="gray")
    label = class_labels[y_train[i]]
    axes[i].set_title(label)
    axes[i].axis("off")
plt.show()
"""
#veri normalizasyonu
x_train = x_train.astype("float32")/255
x_test = x_test.astype("float32")/255

x_train = np.expand_dims(x_train, axis= -1)
x_test = np.expand_dims(x_test, axis= -1)

#one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)


#veri arttırımı (data augmentation)
datagen = ImageDataGenerator(
    rotation_range = 20,
    width_shift_range = 0.2,
    height_shift_range = 0.2,
    shear_range = 0.2,
    zoom_range = 0.2,
    horizontal_flip = True,
    fill_mode = "nearest"
)
datagen.fit(x_train)

# model create compile ve train
model = Sequential()
model.add(Conv2D(32, (3,3),padding="same",activation="relu",input_shape=x_train.shape[1:]))
model.add(Conv2D(32, (3,3),activation="relu"))
model.add(MaxPooling2D(pool_size = (2,2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3,3),padding="same",activation="relu"))
model.add(Conv2D(64, (3,3), activation="relu"))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.3))

model.add(Flatten())
model.add(Dense(512,activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(10, activation="softmax"))

model.summary()

#model derleme
model.compile(
    optimizer=RMSprop(learning_rate = 0.001, decay =1e-6),
    loss = "categorical_crossentropy",
    metrics = ["accuracy"]
)

#model training
history = model.fit(datagen.flow(x_train,y_train,batch_size = 512),
                    epochs = 20,
                    validation_data = (x_test,y_test))

#test ve performans
y_pred = model.predict(x_test)
y_pred_class= np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

report=classification_report(y_true,y_pred_class,target_names=class_labels)
print(report)

plt.figure()
plt.plot(history.history["accuracy"], label = "Train Accuracy")
plt.plot(history.history["val_accuracy"],label = "Validation Accuracy")
plt.title("Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.plot(history.history["loss"], label = "Train Loss")
plt.plot(history.history["val_loss"],marker = "o",label = "Validation Loss")
plt.title("Traing and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

