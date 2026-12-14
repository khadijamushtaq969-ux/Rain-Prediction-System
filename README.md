# 🌧️ Rain Prediction System

### Machine Learning Based Weather Prediction Using Voting and Bagging Classifiers

## 📌 Project Overview

The Rain Prediction System is a Machine Learning project designed to predict rainfall based on different weather parameters.

This project uses Ensemble Learning techniques, including Voting Classifier and Bagging Classifier, to predict whether it will rain or not.

An interactive web application is developed using Streamlit to allow users to enter weather information and receive predictions.

## 🎯 Project Objectives

- Predict rainfall using weather parameters.
- Implement Voting Classifier using Hard Voting.
- Implement Bagging Classifier using Decision Trees.
- Compare the performance of both ensemble models.
- Build an interactive Streamlit dashboard.

## 📊 Dataset Information

- Total Records: 2,500
- Total Columns: 6
- Input Features: 5
- Target Variable: Rain
- Missing Values: None

### Input Features

1. Temperature
2. Humidity
3. Wind Speed
4. Cloud Cover
5. Pressure

## 🤖 Machine Learning Algorithms

- Logistic Regression
- Decision Tree Classifier
- Support Vector Machine (SVM)
- Voting Classifier (Hard Voting)
- Bagging Classifier (5 Decision Trees)

## 📈 Model Performance

| Model | Accuracy |
|---|---:|
| Voting Classifier | 95.8% |
| Bagging Classifier | 99.8% |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## 🖥️ Application Screenshots

### 1. Home Dashboard

<img width="944" height="443" alt="image" src="https://github.com/user-attachments/assets/5419ae23-c5f2-41e8-8872-817d94979269" />


### 2. Prediction Results

<img width="957" height="353" alt="image" src="https://github.com/user-attachments/assets/0598f3ec-6f54-4ba4-9623-d5f7bb34a735" />

## Live Demo

Try the application here:

https://rain-prediction-system-dycqursm33vwt7bi79ksty.streamlit.app/

## 🚀 How to Run the Project Locally

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open Project Folder

```bash
cd Rain-Prediction-System
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit Application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Rain-Prediction-System/
│
├── app.py
├── main.py
├── weather_forecast_data.csv
├── requirements.txt
├── README.md
│
└── screenshots/
    ├── dashboard.png
    └── prediction.png
```

## 👩‍💻 Author

**Khadija Mushtaq**

Machine Learning | Artificial Intelligence | Python

- GitHub: https://github.com/khadijamushtaq969-ux
- LinkedIn: https://www.linkedin.com/in/khadija-mushtaq-550609381/

## 📌 Future Improvements

- Improve model evaluation and generalization.
- Add more weather prediction features.
- Enhance the interactive dashboard.
- Explore additional Machine Learning algorithms.

---

*Developed as a practical Machine Learning and Streamlit project.*
