#import libraries
import pandas as pd
import numpy as np

#LOAD data
df=pd.read_csv(r"./data/TASH.csv")
print(df.head())

#print columns name
print("\n\nColumns Name:\n",df.columns)
#data cleaning
print("\n\nData Cleaning Steps:\n")
# Check for missing values
print("Missing Values:\n", df.isnull().sum())

#Convert 'Date' column to datetime format 
# Ambiguous date (05/10/2026) is interpreted as 5 October under the
# repository's DD/MM/YYYY convention. Confirm this against the source before changing it.
df['report_date'] = pd.to_datetime(df['report_date'], format='mixed', dayfirst=True, errors='coerce')
print("\nConverted 'report_date' to datetime format (DD/MM/YYYY; 05/10/2026 = 5 October 2026).")
#Handle missing values in 'report_date' after conversion
missing_dates = df['report_date'].isnull().sum()
print(f"\nMissing dates: {missing_dates}")
#map result(target) uniques
print("result:", df["result"].nunique())
#pos,positive looklike maping
#value count for map in every colums
value=df.value_counts(dropna=False)
print("\n value count",value)
# Standardize common column naming variations
df["facility"] = df["facility"].str.strip().str.lower()
df["sex"] = df["sex"].str.strip().str.lower()
df["result"] = df["result"].str.strip().str.lower().map({"pos": "positive", "neg": "negative", "positive": "positive", "negative": "negative"})
print(df[["facility", "sex", "result"]].isna().sum())
#Check for age below 0 or null
age_below_0_or_null = df[(df['age'] < 0) | (df['age'].isnull())]
print("Age below 0 or null:", age_below_0_or_null)
#calculate median age not include age_below_0_or_null
df.loc[df["age"] < 0, "age"] = np.nan
df["age"] = df["age"].fillna(df["age"].median())
print("Age below 0 or null after filling:", df[(df['age'] < 0) | (df['age'].isnull())].shape[0])
#2. drop duplicates
print("\n\nduplicated data",df.duplicated().sum())
df.drop_duplicates(inplace=True)
print("\nDuplicates dropped.")
#after cleaning 
print("data after cleaning:\n",df.head())

#weekly positivity rate per facility
weekly_positivity_rate = df.groupby(['facility', pd.Grouper(key='report_date', freq='W')])['result'].apply(lambda x: (x == 'positive').sum() / len(x) * 100).reset_index(name='weekly_positivity_rate')
print("\nWeekly Positivity Rate per Facility:\n", weekly_positivity_rate.head())
# Calculate the week-over-week relative change as a percentage.
weekly_positivity_rate['week_over_week'] = weekly_positivity_rate.groupby('facility')['weekly_positivity_rate'].pct_change(fill_method=None) * 100
print("\nWeek-over-Week Change in Positivity Rate:\n", weekly_positivity_rate.head())

#problem 2

visits = [("P1", 10), ("P2", 3), ("P1", 12), ("P1", 11), ("P2", 20), ("P1", 11)]
# Return patient IDs with >= 3 DISTINCT visit days within any 7-day window.
def frequent_visitors(visits, window=7, min_visits=3):
    from collections import defaultdict
    from datetime import timedelta

    # Create a dictionary to store visit dates for each patient
    patient_visits = defaultdict(set)
    print("Patient Visits Dictionary Initialized.")
    
    # Populate the dictionary with visit dates
    for patient_id, visit_day in visits:
        patient_visits[patient_id].add(visit_day)

    # Identify patients with >= min_visits within the specified window
    frequent_patients = []
    for patient_id, visit_days in patient_visits.items():
        sorted_days = sorted(visit_days)
        for i in range(len(sorted_days)):
            count = 1
            for j in range(i + 1, len(sorted_days)):
                if sorted_days[j] - sorted_days[i] <= window:
                    count += 1
                else:
                    break
            if count >= min_visits:
                frequent_patients.append(patient_id)
                break

    return list(set(frequent_patients))

print("Frequent Visitors:", frequent_visitors(visits))