# CDAC-AI-Bootcamp

Coursework, practice assignments, and lab assessments completed during the CDAC AI Bootcamp, covering tabular data preprocessing, exploratory data analysis (EDA), supervised machine learning, convolutional neural networks (CNNs), classical computer vision with OpenCV, and natural language processing (NLP) text preprocessing.

---

## Repository Structure

```text
CDAC-AI-Bootcamp/
├── README.md
├── Day 1 Assignment/
│   ├── Assignment_Day_1.ipynb
│   ├── Assignment_Day_1.py
│   ├── Practice_Assignment_1_JIET.pdf
│   └── cleaned_titanic.csv
├── Day 2 Assignment/
│   ├── Assignment_Day_2.ipynb
│   ├── default of credit card clients.xls
│   ├── cleaned_credit_card_data.csv
│   └── model_comparison.csv
├── Day 3 Lab Assesment/
│   ├── Lab Assesment Day 3 ts.ipynb
│   ├── Lab_Assesment_Day3.ipynb
│   └── Lab_Assessment_Problem_Statement_VU.pdf
├── Day 4 Assignment/
│   ├── Assignment_Image.jpeg
│   ├── Practice_Assignment_Day_4.ipynb
│   └── Output Images/
│       ├── canny_100_200.jpg
│       ├── canny_150_250.jpg
│       ├── gaussian_3x3.jpg
│       ├── gaussian_5x5.jpg
│       ├── gaussian_7x7.jpg
│       ├── gray_slicing_with_background.jpg
│       ├── gray_slicing_without_background.jpg
│       ├── grayscale.jpg
│       ├── resized.jpg
│       └── shapes.jpg
└── Assignment-5/
    ├── Assignment_Day_5.ipynb
    ├── Practice Assignment 5_JIET.pdf
    ├── product_reviews.csv
    └── Output/
        ├── preprocessed_product_reviews.csv
        └── product_reviews_tfidf.csv
```

---

## Modules Overview

### Day 1 Assignment — Data Preprocessing & EDA (Titanic Dataset)

- **Files:** `Day 1 Assignment/Assignment_Day_1.ipynb`, `Day 1 Assignment/Assignment_Day_1.py`, `Day 1 Assignment/Practice_Assignment_1_JIET.pdf`
- **Output:** `Day 1 Assignment/cleaned_titanic.csv` (775 rows × 15 features)
- **Tasks Covered:**
  - Loaded the `titanic` dataset via `seaborn.load_dataset("titanic")`.
  - Handled missing values by dropping columns with >50% missing data, imputing numeric columns with the median, and imputing categorical columns with the mode.
  - Detected and removed duplicate rows.
  - Converted boolean features to integers, dropped redundant columns (`alive`, `embarked`), and applied one-hot encoding (`pd.get_dummies(..., drop_first=True)`).
  - Evaluated `MinMaxScaler` and `StandardScaler` on `age` and `fare`.
  - Detected outliers in `age` and `fare` using the IQR rule ($1.5 \times \text{IQR}$) and replaced outliers with the non-outlier median before exporting `cleaned_titanic.csv`.
  - Visualized distributions and relationships using histograms with KDE, countplots, survival-rate barplots (`sex`, `class`, `embark_town`), a numeric correlation heatmap, boxplots overlaid with outlier stripplots, and a pairplot.

---

### Day 2 Assignment — Credit Card Default Prediction

- **Files:** `Day 2 Assignment/Assignment_Day_2.ipynb`, `Day 2 Assignment/default of credit card clients.xls`
- **Outputs:** `Day 2 Assignment/cleaned_credit_card_data.csv` (30,000 rows × 24 columns), `Day 2 Assignment/model_comparison.csv`
- **Tasks Covered:**
  - Loaded the Excel dataset using `xlrd` (`header=1`), standardized column names, dropped `ID`, and coerced columns to numeric types.
  - Conducted EDA on class balance (`default.payment.next.month`), feature correlations, `LIMIT_BAL` / `AGE` boxplots, and `PAY_0` repayment status vs. default.
  - Cleaned undocumented category codes (`EDUCATION` `{0, 5, 6} → 4`, `MARRIAGE` `{0} → 3`).
  - Built a scikit-learn `ColumnTransformer` + `Pipeline` (`SimpleImputer` + `StandardScaler` for numeric features; `SimpleImputer` + `OneHotEncoder` for `SEX`, `EDUCATION`, `MARRIAGE`) on an 80/20 stratified split.
  - Tuned `DecisionTreeClassifier` and `LogisticRegression` (with `class_weight="balanced"`) using 5-fold `StratifiedKFold` `GridSearchCV` optimizing `roc_auc`.
  - Evaluated models using classification reports, confusion matrices, ROC curves, and top-15 Decision Tree feature importances.

#### Recorded Model Comparison (`model_comparison.csv`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | 0.7720 | 0.4864 | 0.5539 | 0.5180 | 0.7594 |
| **Logistic Regression** | 0.6785 | 0.3678 | 0.6307 | 0.4646 | 0.7104 |

---

### Day 3 Lab Assessment — CNN Image Classification (Fashion-MNIST)

- **Files:** `Day 3 Lab Assesment/Lab Assesment Day 3 ts.ipynb`, `Day 3 Lab Assesment/Lab_Assesment_Day3.ipynb`, `Day 3 Lab Assesment/Lab_Assessment_Problem_Statement_VU.pdf`
- **Dataset:** `tf.keras.datasets.fashion_mnist` (60,000 training images, 10,000 test images; 28×28 grayscale across 10 clothing/footwear classes)
- **Tasks Covered:**
  - Normalized pixel values to `[0.0, 1.0]` (`float32`), reshaped images to `(28, 28, 1)`, and used a 90/10 train/validation split (54,000 train / 6,000 validation in `Lab Assesment Day 3 ts.ipynb`; `validation_split=0.1` in `Lab_Assesment_Day3.ipynb`).
  - Built a TensorFlow/Keras `Sequential` CNN:
    - `Conv2D(32, (3, 3), activation="relu", padding="same")` → `MaxPooling2D((2, 2))`
    - `Conv2D(64, (3, 3), activation="relu", padding="same")` → `MaxPooling2D((2, 2))`
    - `Flatten()` → `Dense(128, activation="relu")` → `Dropout(0.4)` → `Dense(10, activation="softmax")`
  - Trained for **20 epochs** with `Adam(learning_rate=0.001)`, `batch_size=64`, and `sparse_categorical_crossentropy`.
  - Plotted training vs. validation accuracy and loss curves and evaluated final accuracy and loss on the test set.

*(Note: Both notebooks contain the complete architecture and evaluation code; run all cells to populate saved execution outputs.)*

---

### Day 4 Assignment — Basic Image Processing with OpenCV

- **Files:** `Day 4 Assignment/Practice_Assignment_Day_4.ipynb`, `Day 4 Assignment/Assignment_Image.jpeg`
- **Outputs:** `Day 4 Assignment/Output Images/`
- **Operations Implemented:**
  - **Grayscale Conversion:** `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` → `grayscale.jpg`
  - **Aspect-Ratio Resizing:** Resized to width `500` px → `resized.jpg`
  - **Gaussian Blurring:** Kernel sizes `(3, 3)`, `(5, 5)`, and `(7, 7)` → `gaussian_3x3.jpg`, `gaussian_5x5.jpg`, `gaussian_7x7.jpg`
  - **Canny Edge Detection:** Threshold pairs `(50, 150)`, `(100, 200)`, and `(150, 250)` → saved outputs include `canny_100_200.jpg`, `canny_150_250.jpg`
  - **Geometric Annotations:** Drew rectangles and circles of varying thicknesses and radii → `shapes.jpg`
  - **Gray-Level Slicing:** Highlighted intensities in `[100, 200]` both without background (`gray_slicing_without_background.jpg`) and with background (`gray_slicing_with_background.jpg`)

---

### Day 5 Assignment — Text Preprocessing & TF-IDF (Product Reviews)

- **Files:** `Assignment-5/Assignment_Day_5.ipynb`, `Assignment-5/Practice Assignment 5_JIET.pdf`, `Assignment-5/product_reviews.csv` (20 product reviews)
- **Outputs:** `Assignment-5/Output/preprocessed_product_reviews.csv` (20 rows × 8 columns), `Assignment-5/Output/product_reviews_tfidf.csv` (20 rows × 75 term features)
- **Tasks Covered:**
  - Loaded 20 product reviews (`Review_ID`, `Review_Text`) into a `pandas` DataFrame.
  - Normalized text to lowercase and stripped punctuation, numbers, and special characters using regular expressions.
  - Tokenized cleaned reviews with `nltk.tokenize.word_tokenize` and filtered English stopwords (`nltk.corpus.stopwords`).
  - Applied both stemming (`PorterStemmer`) and lemmatization (`WordNetLemmatizer`).
  - Built a term-count matrix via `CountVectorizer` on lemmatized tokens and computed TF-IDF using the assignment formula ($\text{TF} = 1 + \ln(\text{count} + 1)$, $\text{IDF} = \ln(N / \text{df})$, $\text{TF-IDF} = \text{TF} \times \text{IDF}$).
  - Exported the preprocessed text stages and TF-IDF matrix to CSV.

---

## Tech Stack & Running the Code

- **Languages & Libraries:** Python 3, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xlrd`, `tensorflow`, `opencv-python`, `nltk`
- **Environment Notes:**
  - `Day 1 Assignment/Assignment_Day_1.py` can be run locally with Python (requires `pandas`, `seaborn`, `matplotlib`, `scikit-learn`).
  - The `.ipynb` notebooks for Days 1, 2, 4, and 5 include `google.colab` utilities (`files.upload` / `files.download` / `cv2_imshow`) and are written primarily for **Google Colab** (for Day 2, upload `default of credit card clients.xls` to `/content`; for Day 4, upload `Assignment_Image.jpeg` when prompted; Day 5 embeds its CSV data directly in the notebook).
  - Day 3 notebooks use standard `tensorflow.keras` APIs and run directly in either Google Colab or a local Jupyter environment with TensorFlow installed.
