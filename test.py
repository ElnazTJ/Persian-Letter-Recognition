import cv2
import numpy as np
import joblib


# -----------------------------
# بارگذاری مدل
# -----------------------------

model_data = joblib.load(
    "alphabet_perceptron.pkl"
)

model = model_data["model"]
classes = model_data["classes"]
image_size = model_data["image_size"]


# پردازش تصویر

def preprocess(img):

    # تبدیل به سیاه و سفید

    _, img = cv2.threshold(img,0,255,cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)


    coords = cv2.findNonZero(img)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        img = img[y:y+h, x:x+w]


    size = max(img.shape)

    square = np.zeros(
        (size, size),
        dtype=np.uint8
    )


    y_offset = (size - img.shape[0]) // 2
    x_offset = (size - img.shape[1]) // 2


    square[
        y_offset:y_offset+img.shape[0],
        x_offset:x_offset+img.shape[1]
    ] = img


    img = cv2.resize(
        square,
        image_size
    )


    return img


# گرفتن عکس تست

path = input("Enter image path: ")


# خواندن امن فایل فارسی
img = cv2.imdecode(
    np.fromfile(path,dtype=np.uint8),  # یک آرایه از اطلاعات خام فایل تصویر.
    cv2.IMREAD_GRAYSCALE
)


if img is None:
    print("Image not found!")
    exit()



# preprocessing
img = preprocess(img)



# تبدیل تصویر به بردار
x = img.flatten() / 255.0  

x = np.array([x])



# پیش‌بینی
prediction = model.predict(x)[0]



print("\nPrediction:")
print(classes[prediction])