import sqlite3
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Connect to SQLite Database & Create Table
conn = sqlite3.connect("loan_database.db")
cursor = conn.cursor()

cursor.execute("DROP TABLE IF EXISTS applicants")
cursor.execute("""
CREATE TABLE applicants (
    id INTEGER PRIMARY KEY,
    income REAL,
    credit_score REAL,
    approved INTEGER
)
""")

# 2. Insert Raw Data (Includes Missing/None Values)
raw_applicants = [
    (1, 2000.0, 500.0, 0),
    (2, 2500.0, None, 0),
    (3, 6000.0, 720.0, 1),
    (4, None, 750.0, 1),
    (5, 1800.0, 480.0, 0),
    (6, 7000.0, 780.0, 1)
]
cursor.executemany("INSERT INTO applicants VALUES (?, ?, ?, ?)", raw_applicants)
conn.commit()

# 3. Extract & Clean Data from SQL
cursor.execute("SELECT income, credit_score, approved FROM applicants")
rows = cursor.fetchall()

X_clean, y_clean = [], []
for income, score, approved in rows:
    clean_income = (income if income is not None else 4000.0) / 10000.0
    clean_score = (score if score is not None else 650.0) / 1000.0
    X_clean.append([clean_income, clean_score])
    y_clean.append([float(approved)])

conn.close()

# 4. Train Machine Learning Classification Model
X_tensor = torch.tensor(X_clean, dtype=torch.float32)
y_tensor = torch.tensor(y_clean, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid()
)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

for epoch in range(300):
    loss = criterion(model(X_tensor), y_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 5. Save Trained Model & Test New Applicant
torch.save(model.state_dict(), "loan_model.pth")
print("SQL Data Cleaned & ML Model Saved to loan_model.pth!")

with torch.no_grad():
    new_applicant = torch.tensor([[6500.0 / 10000.0, 740.0 / 1000.0]])
    prob = model(new_applicant).item()
    status = "Approved" if prob >= 0.5 else "Rejected"
    print(f"New Applicant Prediction: {status} (Confidence: {prob*100:.1f}%)")
