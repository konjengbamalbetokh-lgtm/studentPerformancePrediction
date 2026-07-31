# Student Performance Prediction Project
# Beginner Level

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Resolve dataset path relative to this script
script_dir = Path(__file__).resolve().parent
data_path = script_dir / "student_data.csv"
if not data_path.exists():
    data_path = script_dir / "project" / "student_data.csv"

if not data_path.exists():
    raise FileNotFoundError(
        f"Could not find 'student_data.csv'. Expected it at {script_dir / 'student_data.csv'} or {script_dir / 'project' / 'student_data.csv'}"
    )

# Load the dataset
data = pd.read_csv(data_path)

# Display the first 5 rows
print("Student Dataset:")
print(data.head())

# Select input features
X = data[["StudyHours", "Attendance", "Assignments", "PreviousMarks"]]

# Select target column
y = data["Result"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create the Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Make predictions on the test data
predictions = model.predict(X_test)

# Display actual and predicted results
print("\nActual Results:")
print(list(y_test))

print("\nPredicted Results:")
print(list(predictions))

# Calculate model accuracy
accuracy = accuracy_score(y_test, predictions)
print("\nModel Accuracy: {:.2f}%".format(accuracy * 100))

# Predict a new student's performance
print("\n--- Predict New Student ---")

study_hours = float(input("Enter Study Hours per day: "))
attendance = float(input("Enter Attendance Percentage: "))
assignments = int(input("Enter Number of Assignments Completed: "))
previous_marks = float(input("Enter Previous Marks: "))

new_student = [[study_hours, attendance, assignments, previous_marks]]

result = model.predict(new_student)

print("\nPrediction:", result[0])

if result[0] == "Pass":
    print("The student is likely to PASS.")
else:
    print("The student is likely to FAIL.")