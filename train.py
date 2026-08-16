import os
import cv2
import numpy as np
import joblib

from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# مسیر دیتاست
dataset_path = "dataset"

# اندازه ورودی شبکه
image_size = (40, 40)


data = []
labels = []


# پردازش تصویر

def preprocess(img):

    # تبدیل به سیاه و سفید
    _, img = cv2.threshold(img,0,255,cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)


    # حذف حاشیه‌ها و گرفتن خود حرف
    coords = cv2.findNonZero(img)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        img = img[y:y+h, x:x+w]


    # مربع کردن تصویر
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


    # تغییر اندازه
    img = cv2.resize(square,image_size)


    return img



# -----------------------------
# خواندن کلاس‌ها
# -----------------------------

print("Loading dataset...")


folders = [
    f for f in os.listdir(dataset_path)
    if os.path.isdir(
        os.path.join(dataset_path, f)
    )
]


# اگر اسم فولدرها شماره داشت
# مثل 1-alef ، 2-b
if all(
    '-' in f and f.split('-')[0].isdigit()
    for f in folders
):

    folders = sorted(folders,key=lambda x: int(x.split('-')[0]))

else:
    # برای فولدرهای فارسی
    folders = sorted(folders)


print("\nClasses:")

for i, folder in enumerate(folders):
    print(i, "->", folder)


# خواندن تصاویر


for label, folder in enumerate(folders):

    folder_path = os.path.join(dataset_path,folder)


    for file_name in os.listdir(folder_path):

        file_path = os.path.join(folder_path,file_name)


        # خواندن امن فایل‌های فارسی
        img = cv2.imdecode(
            np.fromfile(file_path,dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE
        )


        if img is None:
            print("Cannot read:", file_path)
            continue


        img = preprocess(img)


        # تبدیل تصویر به بردار
        data.append(
            img.flatten() / 255.0
        )


        labels.append(label)

X = np.array(data)
y = np.array(labels)


print("\nTotal images:", len(X))


# تقسیم داده

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# آموزش پرسپترون

print("\nTraining Perceptron...")


model = Perceptron(
    max_iter=2000,
    eta0=0.01,
    random_state=42
)


model.fit(X_train,y_train)


# تست مدل

prediction = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    prediction
)


print(
    f"\nAccuracy: {accuracy*100:.2f}%"
)

# ذخیره مدل

joblib.dump(
    {
        "model": model,
        "classes": folders,
        "image_size": image_size
    },
    "alphabet_perceptron.pkl"
)



print("\nModel saved successfully!")