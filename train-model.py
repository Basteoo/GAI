import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

import joblib

data = pd.read_csv('fighting_training_dataset.csv')

print(data.head())
print(data.info())

X = data.drop('action', axis=1)
Y = data['action']

encoder = LabelEncoder()
Y = encoder.fit_transform(Y)

print(Y)
print(encoder.classes_)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42,stratify=Y)

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(len(encoder.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, Y_train, epochs=50, batch_size=32, validation_split=0.2)

loss,accuracy = model.evaluate(X_test, Y_test)
print(f'Test Loss: {loss}, Test Accuracy: {accuracy}')

model.save("fighter_ai.keras")

joblib.dump(encoder, 'label_encoder.pkl')
joblib.dump(scaler, 'scaler.pkl')

prediction = model.predict(X_test[:1])
print(f'Prediction: {prediction}')

predicted_class = prediction.argmax(axis=1)[0]
print(f'Predicted Class: {predicted_class}, Actual Class: {Y_test[0]}')

predicted_action = encoder.inverse_transform([predicted_class])[0]
print(f'Predicted Action: {predicted_action}')
