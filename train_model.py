import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv('sleep_data.csv')

# Mappings
gender_map = {'Male': 1, 'Female': 0, 'Other': 2}
meal_map = {'Early': 0, 'Normal': 1, 'Late': 2}
schedule_map = {'Regular': 1, 'Irregular': 0}

data['Gender'] = data['Gender'].map(gender_map)
data['MealTiming'] = data['MealTiming'].map(meal_map)
data['SleepScheduleConsistency'] = data['SleepScheduleConsistency'].map(schedule_map)

data = data.fillna(0)

X = data[['Age', 'Gender', 'Weight', 'BMI', 'CaffeineIntake_mg',
          'AlcoholConsumption_days_week', 'MealTiming', 'ExerciseFrequency_days_week',
          'StressLevel', 'ScreenTime_hours', 'SleepScheduleConsistency',
          'SleepDurationPreference_hours']]
y = data['SleepQuality']

model = LinearRegression()
model.fit(X, y)

pickle.dump(model, open('sleep_lr_model.pkl', 'wb'))
print("Model trained and saved!")
