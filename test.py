import numpy as np
import cv2
from tensorflow.keras.datasets import mnist

# 載入 MNIST 數據集
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 取出第1到第10張圖像
images = x_train[:10]

# 重新調整大小，使所有圖像都在一行顯示
# 可以調整為 5行2列 或 2行5列等樣式
# 這裡我們選擇5行2列，將其拼接在一起
row1 = np.hstack([cv2.resize(images[i],(256,256)) for i in range(5)])  # 拼接前5張圖像
row2 = np.hstack([cv2.resize(images[i],(256,256)) for i in range(5, 10)])  # 拼接後5張圖像

# 將這兩行拼接起來，成為一個大圖
big_image = np.vstack([row1, row2])

# 顯示拼接後的大圖
cv2.imshow("Images 1-10", big_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
