# Titanic Survival Prediction

## Project Overview

This project implements a machine learning solution to predict passenger survival on the Titanic using the famous Kaggle dataset. The analysis is conducted in a Jupyter notebook (`titanic_survival_project.ipynb`), which covers data exploration, preprocessing, model training, evaluation, and deployment. The project demonstrates a complete end-to-end machine learning workflow, including feature engineering, hyperparameter tuning, and model persistence.

The goal is to build predictive models that can accurately classify whether a passenger survived the Titanic disaster based on features such as age, gender, class, and more. Two primary models are explored: Logistic Regression and Random Forest, with the latter being optimized for better performance.

## Table of Contents

- [Project Overview](#project-overview)
- [Installation and Setup](#installation-and-setup)
- [Data Description](#data-description)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Modeling Approach](#modeling-approach)
- [Results and Evaluation](#results-and-evaluation)
- [Usage](#usage)
- [Dependencies](#dependencies)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## Installation and Setup

### Prerequisites

- Python 3.7 or higher
- Jupyter Notebook or JupyterLab for running the notebook
- Virtual environment (recommended)

### Setup Instructions

1. Clone or download this repository to your local machine.

2. Navigate to the project directory:
   ```
   cd Titanic-Survival-Prediction
   ```

3. Create a virtual environment:
   ```
   python -m venv venv
   ```

4. Activate the virtual environment:
   - On Windows: `venv\Scripts\activate`
   - On macOS/Linux: `source venv/bin/activate`

5. Upgrade pip:
   ```
   python -m pip install --upgrade pip
   ```

6. Install the required packages:
   ```
   pip install -r requirements2.txt
   ```

   Alternatively, install packages directly:
   ```
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost joblib
   ```

7. Launch Jupyter Notebook:
   ```
   jupyter notebook
   ```

8. Open `titanic_survival_project.ipynb` and run the cells sequentially.

## Data Description

The project uses the Titanic dataset, which can be sourced from two options:

- **Kaggle Dataset**: Download `train.csv` from the [Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic) competition and place it in a `data/` directory.
- **Seaborn Dataset**: For quick experimentation, the notebook can load the Titanic dataset directly from Seaborn.

Key features used in the analysis:
- `Pclass`: Passenger class (1st, 2nd, 3rd)
- `Sex`: Gender of the passenger
- `Age`: Age in years
- `SibSp`: Number of siblings/spouses aboard
- `Parch`: Number of parents/children aboard
- `Fare`: Passenger fare
- `Embarked`: Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

Target variable:
- `Survived`: Survival (0 = No, 1 = Yes)

## Exploratory Data Analysis (EDA)

The notebook includes comprehensive EDA to understand the data distribution and relationships:

- **Data Overview**: Displays the first few rows, data types, and missing value counts.
- **Visualizations**:
  - Survival count plot
  - Passenger class vs. survival count plot

Example visualizations from the notebook:

![Survival Counts](https://via.placeholder.com/600x400?text=Survival+Counts+Plot)  
*Figure 1: Distribution of survival outcomes.*

![Pclass vs Survived](https://via.placeholder.com/600x400?text=Pclass+vs+Survived+Plot)  
*Figure 2: Survival rates by passenger class.*

(Note: Replace placeholder images with actual output images if available in your environment.)

## Modeling Approach

### Preprocessing Pipeline

The project uses scikit-learn's `Pipeline` and `ColumnTransformer` for robust preprocessing:

- **Numeric Features**: Imputation with median, followed by standard scaling.
- **Categorical Features**: Imputation with most frequent value, followed by one-hot encoding.

### Models Trained

1. **Logistic Regression**: Baseline linear model.
2. **Random Forest**: Ensemble method with hyperparameter tuning using GridSearchCV.

### Hyperparameter Tuning

GridSearchCV is applied to the Random Forest model with the following parameters:
- `n_estimators`: [50, 100]
- `max_depth`: [None, 5, 10]

The best model is selected based on cross-validation accuracy.

### Model Persistence

The optimized Random Forest pipeline (including preprocessing) is saved using `joblib` for later inference.

## Results and Evaluation

### Model Performance

- **Logistic Regression Accuracy**: ~78-82% (varies by data split)
- **Random Forest Accuracy**: ~80-85% (after tuning)

Detailed classification reports include precision, recall, and F1-score for both classes.

### Feature Importances

The Random Forest model provides feature importance scores, visualized in `feature_importances.png`:

![Feature Importances](feature_importances.png)  
*Figure 3: Feature importance from the Random Forest model.*

### Confusion Matrix and ROC-AUC

The notebook evaluates models using confusion matrices and ROC-AUC scores for comprehensive assessment.

## Usage

### Running the Notebook

1. Follow the installation steps above.
2. Open `titanic_survival_project.ipynb` in Jupyter.
3. Execute cells in order as described in the notebook to:
   - Load and explore data
   - Perform EDA
   - Train and evaluate models
   - Save the best model

### Using the Saved Model

To make predictions on new data:

```python
import joblib

# Load the saved pipeline
loaded_model = joblib.load('models/titanic_pipeline_rf.joblib')

# Prepare new data (must match training feature format)
new_data = pd.DataFrame({
    'Pclass': [3],
    'Sex': ['male'],
    'Age': [25],
    'SibSp': [0],
    'Parch': [0],
    'Fare': [7.25],
    'Embarked': ['S']
})

# Make predictions
predictions = loaded_model.predict(new_data)
probabilities = loaded_model.predict_proba(new_data)

print("Predictions:", predictions)
print("Probabilities:", probabilities)
```

### Generating Submissions

The notebook includes code to create submission files (`submission.csv`) for Kaggle competitions using the `test.csv` data.

## Dependencies

All required packages are listed in `requirements2.txt`:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- xgboost
- joblib

## Project Structure

```
Titanic-Survival-Prediction/
│
├── titanic_survival_project.ipynb    # Main Jupyter notebook
├── requirements2.txt                 # Python dependencies
├── README.md                         # This file
├── train.csv                         # Training data (Kaggle)
├── test.csv                          # Test data (Kaggle)
├── gender_submission.csv             # Sample submission (Kaggle)
├── submission.csv                    # Generated predictions
├── feature_importances.png           # Feature importance visualization
├── models/
│   └── titanic_pipeline_rf.joblib    # Saved Random Forest pipeline
└── data/                             # Optional directory for data files
```

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request with your improvements. Ensure that any changes maintain the project's focus on clear, educational machine learning practices.


---

For questions or issues, please open an issue on the GitHub repository.
