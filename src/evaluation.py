import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import os

# Load data
y_test = np.load("data_outputs/y_test.npy")
predictions = np.load("data_outputs/predictions.npy")

y_pred = np.argmax(predictions, axis=1)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Classification report
report = classification_report(y_test, y_pred)

# Save results
os.makedirs("results", exist_ok=True)

with open("results/metrics.txt", "w") as f:
    f.write(f"Accuracy: {accuracy:.2f}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))
    f.write("\n\nClassification Report:\n")
    f.write(report)

# Plot confusion matrix
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.savefig("results/confusion_matrix.png")
plt.show()

print("✅ Evaluation complete. Results saved.")