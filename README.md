
````markdown
# Persian Letter Recognition

A machine learning project for recognizing Persian letters from images using a **Scikit-learn Perceptron** classifier.

The model is trained on images of Persian letters and can predict the letter contained in a new input image.

---

## Project Structure

```text
Persian-Letter-Recognition/
│
├── alphabet_perceptron.pkl
├── train.py
├── test.py
└── .gitignore
````

---

## How It Works

The project uses a **Scikit-learn Perceptron** to classify Persian letters.

Before training or prediction, images go through several preprocessing steps:

1. Convert the image to grayscale.
2. Apply binary thresholding using Otsu's method.
3. Remove unnecessary borders around the letter.
4. Convert the image into a square shape.
5. Resize the image to **40 × 40 pixels**.
6. Flatten the image into a one-dimensional vector.
7. Normalize pixel values to the range **0–1**.

The processed image is then used as the input to the Perceptron.

---

## Training

The training script is:

```text
train.py
```

The script reads the dataset from:

```text
dataset/
```

Each subfolder represents one Persian letter.

The images are loaded, preprocessed, and divided into training and testing sets using an **80/20 split**.

The Perceptron is configured with:

* `max_iter = 2000`
* `eta0 = 0.01`
* `random_state = 42`

After training, the model is evaluated using accuracy and saved as:

```text
alphabet_perceptron.pkl
```

### Dataset

The dataset is **not included in this repository**.

It is intentionally excluded because the dataset contains a large number of image files and is not necessary for running the already-trained model.

Therefore, **`train.py` cannot be executed directly after cloning this repository unless the required dataset is provided separately**.

The expected dataset structure is:

```text
dataset/
├── letter_1/
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── letter_2/
│   ├── image1.png
│   ├── image2.png
│   └── ...
└── ...
```

The folder names are used as the class labels.

---

## Prediction

The prediction script is:

```text
test.py
```

Unlike the training script, **the dataset is not required for prediction**.

The script loads the already-trained model from:

```text
alphabet_perceptron.pkl
```

It then asks for the path of an input image:

```text
Enter image path:
```

The image is preprocessed in the same way as the training images and passed to the trained Perceptron.

The predicted Persian letter is then displayed:

```text
Prediction:
ب
```

---

## Requirements

Install the required Python packages with:

```bash
pip install numpy opencv-python scikit-learn joblib
```

---

## Running the Project

### Predict a Persian Letter

The trained model is already included in the repository, so prediction can be performed without the dataset.

Run:

```bash
python test.py
```

Then enter the path of the image you want to classify.

### Train the Model

Training requires the dataset.

Place the dataset in:

```text
dataset/
```

Then run:

```bash
python train.py
```

The trained model will be saved as:

```text
alphabet_perceptron.pkl
```

---

## Model File

The repository includes the trained model:

```text
alphabet_perceptron.pkl
```

This allows the prediction script to be used without downloading or generating the training dataset.

---

## Notes

* The model is designed for Persian letter images.
* Input images are converted to grayscale before processing.
* The same preprocessing pipeline is used during both training and prediction.
* The dataset is not included in the repository.
* `train.py` requires the dataset to be available locally.
* `test.py` only requires the trained `.pkl` model and an input image.

---

## Technologies

* **Python**
* **Scikit-learn**
* **OpenCV**
* **NumPy**
* **Joblib**

---

## Project Goal

The goal of this project is to explore a simple machine learning approach for **Persian letter recognition** using image preprocessing and a Perceptron classifier.

```
```
