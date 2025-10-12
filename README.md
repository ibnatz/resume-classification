# 📄 Resume Classification & Screening System

An intelligent resume screening and classification system that automatically categorizes resumes into relevant job roles using machine learning and natural language processing. This system processes resume text and classifies them into 24 different job categories with up to 73.6% accuracy.

## 📊 Project Overview

This project implements a machine learning pipeline to automatically screen and classify resumes into predefined job categories. The system processes resume text using TF-IDF vectorization and employs multiple classification algorithms to match candidates with appropriate job roles.

## 🎯 Features

- **Automated Resume Processing** - Extract and preprocess text from resume documents
- **Comprehensive Text Cleaning** - NLP preprocessing including lowercasing, punctuation removal, and stopword elimination
- **Multiple ML Algorithms** - Comparison of Naive Bayes, Logistic Regression, and Linear SVC models
- **Job Role Classification** - Categorize resumes into 24 specific job categories
- **Performance Evaluation** - Detailed metrics and visualization of model performance
- **Model Persistence** - Save and reload trained models for production use

## 🛠 Technical Stack

### Machine Learning & NLP
- **Python** - Core programming language
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning algorithms and utilities
- **re** - Regular expressions for text cleaning
- **Google Colab** - Cloud-based execution environment

### Data Visualization
- **matplotlib** - Plotting and visualization
- **seaborn** - Statistical data visualization

### Machine Learning Models
- **Multinomial Naive Bayes** - Probabilistic classification
- **Logistic Regression** - Linear classification with probability estimates
- **Linear SVC** - Support Vector Classification with linear kernel

## 📈 Model Performance

| Model | Accuracy | Macro F1-Score |
|-------|----------|----------------|
| Linear SVC | 73.6% | 68.7% |
| Logistic Regression | 65.6% | 57.7% |
| Multinomial Naive Bayes | 53.1% | 43.7% |

**Best Performing Model**: Linear SVC with 73.6% accuracy

## 🔧 Installation & Setup

### Prerequisites
- Python 3.7+
- Jupyter Notebook or Google Colab
- Required Python packages

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/ibnatz/resume-classification.git
   cd resume-classification
   ```

2. **Install required packages**
   ```bash
   pip install scikit-learn pandas matplotlib seaborn joblib
   ```

3. **Download the dataset**
   - The project uses the Resume dataset from Kaggle
   - Place the CSV file in the `dataset_files/Resume/` directory

## 🚀 Usage

### Running in Google Colab

1. **Upload the notebook** to Google Colab
2. **Install dependencies** in the first cell:
   ```python
   !pip install -q scikit-learn pandas matplotlib seaborn joblib
   ```

3. **Upload your dataset** when prompted
4. **Execute cells sequentially** to:
   - Load and preprocess data
   - Train classification models
   - Evaluate performance
   - Save trained models

### Model Training Pipeline

1. **Data Loading & Preprocessing**
   - Load resume dataset (2484 samples, 24 categories)
   - Clean text: lowercasing, punctuation removal, whitespace normalization
   - Handle special characters and HTML tags

2. **Feature Engineering**
   - TF-IDF vectorization with n-grams (1,2)
   - Maximum features: 10,000
   - English stopwords removal
   - Sublinear TF scaling

3. **Model Training**
   - Train-test split (80-20)
   - Multiple algorithm comparison
   - Label encoding for 24 job categories

4. **Evaluation & Deployment**
   - Performance metrics calculation
   - Model persistence using joblib
   - Prediction function for new resumes

### Making Predictions

```python
def predict_resume(text):
    clean = clean_text(text)
    vec = tfidf.transform([clean])
    label_id = best_model.predict(vec)[0]
    return le.inverse_transform([label_id])[0]

# Example usage
prediction = predict_resume("Experienced Python developer with machine learning and REST API experience.")
print(prediction)  # Output: ENGINEERING
```

## 📊 Dataset Information

The project uses a resume dataset containing 2,484 resumes across 24 job categories:

### Dataset Statistics
- **Total resumes**: 2,484
- **Number of categories**: 24
- **Features**: Resume text (HTML and raw text formats)
- **Labels**: Job categories

### Job Categories (24 classes)
- ACCOUNTANT, ADVOCATE, AGRICULTURE, APPAREL, ARTS, AUTOMOBILE
- AVIATION, BANKING, BPO, BUSINESS-DEVELOPMENT, CHEF, CONSTRUCTION
- CONSULTANT, DESIGNER, DIGITAL-MEDIA, ENGINEERING, FINANCE, FITNESS
- HEALTHCARE, HR, INFORMATION-TECHNOLOGY, PUBLIC-RELATIONS, SALES, TEACHER

## 🔍 Technical Details

### Text Preprocessing Pipeline
1. **Text Cleaning** - Remove special characters, numbers, HTML tags, extra spaces
2. **Lowercasing** - Convert all text to lowercase
3. **Whitespace Normalization** - Remove extra whitespace and newlines
4. **TF-IDF Vectorization** - Convert text to numerical features with n-grams

### Model Configuration
- **Linear SVC**: Default parameters with L2 regularization
- **Logistic Regression**: Maximum 1000 iterations
- **Multinomial Naive Bayes**: Default parameters

### Evaluation Metrics
- **Accuracy** - Overall classification correctness
- **Macro F1-Score** - Harmonic mean of precision and recall (average across classes)
- **Confusion Matrix** - Detailed classification breakdown

## 📈 Results Analysis

### Key Findings
- **Linear SVC outperforms** other models with 73.6% accuracy
- **Class imbalance** observed across categories
- **Engineering and IT** categories show better prediction accuracy
- **Rarer categories** have lower recall due to limited training examples

### Performance Insights
- The model handles technical roles (ENGINEERING, INFORMATION-TECHNOLOGY) well
- Some confusion occurs between related business roles (HR, BUSINESS-DEVELOPMENT, CONSULTANT)
- Data augmentation for rare categories could improve overall performance


### Advanced Features
- **Resume Scoring** - Quality assessment and ranking
- **Experience Level Detection** - Junior/Mid/Senior classification
- **Web Interface** - User-friendly web application
- **Real-time Processing** - Live resume screening


## 🙏 Acknowledgments

- Dataset: Snehaan Bhawal from Kaggle
- Google Colab for computational resources
- Open-source machine learning community

## 📞 Contact

For questions, suggestions, or collaborations:
- **GitHub**: [ibnatz](https://github.com/ibnatz)
- **Project Repository**: [resume-classification](https://github.com/ibnatz/resume-classification)

---

