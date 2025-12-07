import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load data
data = pd.read_csv(
    "healthcare_noshows_appt.csv",
    parse_dates=["AppointmentDads", "ds"]
)

# Copy and clean
data1 = data.copy()

# Convert categorical to codes (exclude PatientId and AppointmentID)
for col in ["Gender", "Neighbourhood"]:
    data1[col] = data1[col].astype("category").cat.codes

# Extract time features
data1["noshow_week"] = data1["AppointmentDay"].dt.weekday
data1["noshow_month"] = data1["AppointmentDay"].dt.month

# Drop IDs and ds (not useful for numeric analysis)
data1 = data1.drop(columns=["PatientId", "AppointmentID", "ds"])

# Correlation matrix (optional)
corr = data1.corr(numeric_only=True)

# Group by actual appointment date (daily)
time_data = data1.groupby("AppointmentDay").mean(numeric_only=True)

# Reindex to continuous daily range
all_days = pd.date_range(start=data1["AppointmentDay"].min(),
                         end=data1["AppointmentDay"].max(),
                         freq="D")
time_data = time_data.reindex(all_days)
time_data = time_data.ffill()

# Normalize values
scaler = MinMaxScaler()
normal = pd.DataFrame(
    scaler.fit_transform(time_data),
    index=time_data.index,
    columns=time_data.columns
)

# --- Plot 1: raw normalized values ---
plt.figure(figsize=(14, 8))
for column in normal.columns:
    plt.plot(normal.index, normal[column], label=column, linewidth=2, alpha=0.8)

plt.xlabel('Date')
plt.ylabel('Normalized Value (0-1 scale)')
plt.title('Time Series of Normalized Variables - Cancellation Data')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --- Plot 2: smoothed rolling average ---
plt.figure(figsize=(14, 8))
for column in normal.columns:
    rolling_avg = normal[column].rolling(window=7).mean()
    plt.plot(normal.index, rolling_avg, label=f'{column} (7-day avg)', linewidth=2)

plt.xlabel('Date')
plt.ylabel('Normalized Value (7-day rolling average)')
plt.title('Smoothed Time Series Trends - 7-Day Rolling Average')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
a