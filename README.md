# 🎮 Fighting Game AI — Neural Network-Based Game Agent

A machine-learning-powered fighting game AI that predicts in-game actions using a trained neural network. The model analyzes the current game state, including player positions, health, distance, and attack status, to predict the next action.

The project uses **Python, TensorFlow/Keras, Scikit-learn, and FastAPI** to build, train, and serve the AI model.

## 🚀 Project Overview

This project aims to create an AI opponent for a fighting game using supervised machine learning.

A neural network is trained on gameplay data to recognize game situations and predict appropriate actions. The trained model is then deployed through a FastAPI server, which receives game-state information and returns the predicted action.

## 🧠 How It Works

The AI follows this workflow:

1. **Data Collection:** Uses a gameplay dataset containing game-state features and corresponding action labels.
2. **Data Preprocessing:** Applies StandardScaler to numerical features and LabelEncoder to action labels.
3. **Model Training:** Trains a feed-forward neural network using TensorFlow/Keras.
4. **Model Deployment:** Saves the trained model and preprocessing objects.
5. **Action Prediction:** FastAPI receives game-state information and returns the predicted action.

## 🏗️ Neural Network Architecture

The project uses a feed-forward neural network with the following architecture:

| Layer | Configuration |
|---|---|
| Input Layer | 9 game-state features |
| Hidden Layer 1 | 64 neurons, ReLU |
| Hidden Layer 2 | 64 neurons, ReLU |
| Output Layer | Softmax activation |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Training Epochs | 50 |
| Batch Size | 32 |

The output layer predicts one of the available action classes from the training dataset.

## 🎯 Game-State Features

The model uses 9 input features:

| Feature | Description |
|---|---|
| playerX | Player's horizontal position |
| playerY | Player's vertical position |
| aiX | AI character's horizontal position |
| aiY | AI character's vertical position |
| distance | Distance between player and AI |
| playerHealth | Player's health |
| aiHealth | AI character's health |
| playerAttacking | Player's attack status |
| aiAttacking | AI character's attack status |

## 🛠️ Technologies Used

- **Python** – Main programming language
- **TensorFlow / Keras** – Neural network development and training
- **Pandas** – Dataset handling
- **NumPy** – Numerical operations
- **Scikit-learn** – Data preprocessing and dataset splitting
- **FastAPI** – Model deployment and prediction API
- **Joblib** – Saving and loading preprocessing objects

## 📂 Project Structure

```text
Fighting-Game-AI/
│
├── testImg/
│
├── ai_server.py
├── train-model.py
├── fighter_ai.keras
├── fighting_training_dataset.csv
├── label_encoder.pkl
├── scaler.pkl
├── testhtml.html
│
└── README.md
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Fighting-Game-AI
```

**2. Install dependencies**

```bash
pip install pandas numpy scikit-learn tensorflow fastapi uvicorn joblib
```

**3. Train the model**

Make sure the training dataset is available in the project directory.

```bash
python train-model.py
```

This generates the trained neural network model and preprocessing files:

- fighter_ai.keras
- scaler.pkl
- label_encoder.pkl

**4. Start the AI prediction server**

```bash
uvicorn ai_server:app --reload
```

The FastAPI server will run locally at:

`http://127.0.0.1:8000`

## 🔌 API Usage

The project provides a REST API endpoint for AI action prediction.

**Endpoint:**

```http
POST /predict
```

**Example Request:**

```json
{
  "playerX": 100,
  "playerY": 200,
  "aiX": 300,
  "aiY": 200,
  "distance": 200,
  "playerHealth": 100,
  "aiHealth": 100,
  "playerAttacking": false,
  "aiAttacking": false
}
```

**Example Response:**

```json
{
  "action": "predicted_action"
}
```

The returned action is determined by the trained model and the action classes in the dataset.

## 🎯 Key Learning Outcomes

- Understanding supervised machine learning.
- Building a feed-forward neural network using TensorFlow/Keras.
- Working with gameplay datasets and feature engineering.
- Implementing data preprocessing and label encoding.
- Deploying machine learning models using FastAPI.
- Building a real-time prediction API workflow.

## 🔮 Future Improvements

- Improve AI decision-making using reinforcement learning.
- Collect more gameplay data to improve model generalization.
- Experiment with different neural network architectures.
- Evaluate prediction accuracy and real-time inference performance.
- Improve the AI's ability to adapt to different player strategies.

## 👨‍💻 Author

**Atul Yadav**

BSc Applied AI & Data Science  
Interested in Machine Learning, Artificial Intelligence, Neural Networks, and Generative AI.

