# Handwritten Digit Recognition with a CNN

A Keras notebook for classifying grayscale images of handwritten digits (10 classes) using a convolutional neural network.

## Objective and Dataset

The notebook downloads the [Kaggle Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer) data (`train.csv` and `test.csv`) through the Kaggle CLI. It does not use a built-in Keras dataset loader.

## Technologies

Python, Pandas, NumPy, TensorFlow/Keras, scikit-learn, Matplotlib, and Seaborn.

## Method

The notebook separates labels from pixel features, normalizes pixel values, reshapes images, creates a train/validation split, and trains an augmented CNN. It plots training curves and a confusion matrix.

## Results and Evaluation

The notebook records **99.23% validation accuracy**. Its final cell labels a score as test accuracy but calls `model.evaluate(x_train, y_train)`, so that value is a training-set result, not a held-out Kaggle test score. No valid Kaggle test-set accuracy is reported.

## Run

The notebook targets Google Colab. Open `Digit Recognition classification.ipynb`, configure Kaggle API credentials, download the competition files, and run the cells in order. Kaggle account access and acceptance of competition rules may be required. Install the Python libraries imported by the notebook, including TensorFlow/Keras, Pandas, NumPy, scikit-learn, Matplotlib, and Seaborn.