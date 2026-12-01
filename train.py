import joblib
from model import train_model

model, accuracy, X_test = train_model()

# Save model artifact
joblib.dump(model, "model.joblib")

print(f"Model Accuracy: {accuracy:.4f}")
print("Model successfully saved!")
