import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
# cancel = pd.read_csv("Client Cancellations0.csv")
# booking = pd.read_csv("Future Bookings (All Clients)0.csv")
# no_show = pd.read_csv("hair_salon_no_show_wrangled_cancel.csv")
# no_show_report = pd.read_csv("No-show Report0.csv")

cancel = pd.read_csv(
    "Client Cancellations0.csv",
    parse_dates=["Cancel Date", "Booking Date"]
)
cancel_encoded = cancel.copy()
for col in ['Service', 'Staff', 'Canceled By']:
    cancel_encoded[col] = cancel_encoded[col].astype('category').cat.codes

cancel_encoded['Cancel_Weekday'] = cancel['Cancel Date'].dt.weekday
cancel_encoded['Cancel_Month'] = cancel['Cancel Date'].dt.month

# Get correlation matrix
corr = cancel_encoded.corr(numeric_only=True)

# Create a time-based index for line plotting (using Cancel Date)
# Group by date to create time series data
time_series_data = cancel_encoded.groupby('Cancel Date').mean(numeric_only=True)

# If you want to include all dates (even those without cancellations)
all_dates = pd.date_range(start=cancel_encoded['Cancel Date'].min(), 
                         end=cancel_encoded['Cancel Date'].max(), 
                         freq='D')
time_series_data = time_series_data.reindex(all_dates)

# Fill missing values with forward fill or interpolation
time_series_data = time_series_data.ffill()

# Normalize the data to common scale (0-1) for better comparison
scaler = MinMaxScaler()
normalized_data = pd.DataFrame(
    scaler.fit_transform(time_series_data),
    index=time_series_data.index,
    columns=time_series_data.columns
)

# Create the line plot
plt.figure(figsize=(14, 8))

# Plot each normalized variable
for column in normalized_data.columns:
    plt.plot(normalized_data.index, normalized_data[column], 
             label=column, linewidth=2, alpha=0.8)

plt.xlabel('Date')
plt.ylabel('Normalized Value (0-1 scale)')
plt.title('Time Series of Normalized Variables - Cancellation Data')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Additional: Plot rolling averages to see trends more clearly
plt.figure(figsize=(14, 8))

# 7-day rolling average to smooth the data
for column in normalized_data.columns:
    rolling_avg = normalized_data[column].rolling(window=7).mean()
    plt.plot(normalized_data.index, rolling_avg, 
             label=f'{column} (7-day avg)', linewidth=2)

plt.xlabel('Date')
plt.ylabel('Normalized Value (7-day rolling average)')
plt.title('Smoothed Time Series Trends - 7-Day Rolling Average')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()