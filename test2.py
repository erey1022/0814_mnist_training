import numpy as np
import cv2
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.callbacks import EarlyStopping
# 載入 MNIST 數據集
(x_train, y_train), (x_test, y_test) = mnist.load_data()

new_x_train=x_train.astype("float32")/255.0
new_x_test=x_test.astype("float32")/255.0

new_y_train=to_categorical(y_train)
new_y_test=to_categorical(y_test)

print(new_y_train[0])

model =Sequential(
    [
        Flatten(input_shape=(28,28)), #input layer x1
        Dense(128,activation="relu"),#Hidden layer x2
        Dense(64,activation="relu"),#Hidden layer x2
        Dense(10,activation="softmax"),#output layer x2
    ]
)
model.summary()
model.compile(optimizer="adam", loss = "categorical_crossentropy",metrics=["accuracy"])
earlyStop=EarlyStopping(min_delta= 0.001,patience=10)
model.fit(new_x_train,new_y_train,epochs = 5,batch_size=32,validation_split=0.2,callbacks=[earlyStop])
model.save("my_nn_model.h5")
loss,accuracy=model.evaluate(new_x_test,new_y_test)
print(accuracy)
predictions=model.predict(new_x_test[:5])
# [print(predictions[i])  or cv2.imshow("win", x_test[i]) or cv2.waitKey(0) for i in range(len(predictions))]
for i in range(len(predictions)):
    predicted_label = [j for j in range(len(predictions[i])) if predictions[i][j] == max(predictions[i])]
    actual_label = y_test[i]   
    result = "correct" if predicted_label  == actual_label else "not correct"
    print(f"Prediction: {predicted_label}, Actual: {actual_label} → {result}")
    cv2.imshow("win", x_test[i])
    cv2.waitKey(0)