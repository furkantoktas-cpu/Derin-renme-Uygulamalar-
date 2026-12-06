#veri seti hazırlama
from keras.datasets import cifar10
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.models import Sequential
from keras.layers import Dense, Flatten
from keras.models import load_model

import matplotlib.pyplot as plt

#veri seti yükleme
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
"""
plt.figure(figsize=(10, 5))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(x_train[i])
    plt.title(f'Class: {y_train[i][0]}')
    plt.axis('off')
plt.show()
"""
#normalizasyon
x_train = x_train.astype("float32")/255
x_test = x_test.astype("float32") / 255

y_train = to_categorical(y_train,10)
y_test = to_categorical(y_test,10)

#model oluşturması
model = Sequential()

model.add(Flatten(input_shape=(32,32,3)))
model.add(Dense(512, activation="relu"))
model.add(Dense(256, activation="tanh"))

model.add(Dense(10,activation="softmax"))
model.summary()

#model derlenmesi
model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

#callback , model eğitimi ve earlystop
early_stopping = EarlyStopping(monitor="val_loss",patience=5,restore_best_weights=True)
checkpoint=ModelCheckpoint("ann_best_models.keras",monitor="val_loss",save_best_only=True)

history = model.fit(x_train,y_train,
                    epochs = 10,
                    batch_size=60,
                    validation_split=0.2,
                    callbacks=[early_stopping,checkpoint])

#modelin test verisi ve gorsellestirme

test_loss,test_acc=model.evaluate(x_test,y_test)
print(f"test loss: {test_loss},test acc: {test_acc}")

plt.figure()
plt.plot(history.history["accuracy"],marker= "o", label = "Train Accuracy")
plt.plot(history.history["val_accuracy"],marker = "o",label = "Validation Accuracy")
plt.title("ANN Accuracy on CIFAR-10 Dataset")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.plot(history.history["loss"],marker= "o", label = "Train Loss")
plt.plot(history.history["val_loss"],marker = "o",label = "Validation Loss")
plt.title("ANN Accuracy on CIFAR-10 Dataset")
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.legend()
plt.grid(True)
plt.show()

model.save("CIFAR-10_model.keras")





