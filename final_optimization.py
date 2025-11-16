import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import lightgbm as lgb
import optuna
import warnings
warnings.filterwarnings('ignore')

# --- 1. 데이터 로드 및 피처 엔지니어링 ---
print("--- 데이터 로드 및 피처 엔지니어링 중... ---")
# (이전 스크립트와 동일한 피처 엔지니어링 과정)
df_train = pd.read_csv('travel_records.csv')
df_test = pd.read_csv('test_features.csv')
df_airlines = pd.read_csv('Airlines.csv')
df_train.dropna(subset=['ArrDel15', 'AirTime'], inplace=True)
df_train['ArrDel15'] = df_train['ArrDel15'].astype(int)
df_train['Route'] = df_train['Origin'] + '_' + df_train['Dest']
df_test['Route'] = df_test['Origin'] + '_' + df_test['Dest']
avg_air_time_per_route = df_train.groupby('Route')['AirTime'].mean().to_dict()
df_train['BufferTime'] = df_train['CRSElapsedTime'] - df_train['Route'].map(avg_air_time_per_route)
df_test['BufferTime'] = df_test['CRSElapsedTime'] - df_test['Route'].map(avg_air_time_per_route)
def feature_engineer_ultimate(df):
    df['FlightDate'] = pd.to_datetime(df['FlightDate'])
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['FlightDate'].dt.dayofyear / 365.25)
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['CRSDepHour'] = df['CRSDepTime'] // 100
    df['CRSDepHour_sin'] = np.sin(2 * np.pi * df['CRSDepHour'] / 24)
    df['Season'] = df['Month'].apply(lambda x: 'Winter' if x in [12, 1, 2] else ('Summer' if x in [6, 7, 8] else 'Spring/Fall'))
    df['Airline_Origin'] = df['IATA_Code_Marketing_Airline'] + '_' + df['Origin']
    df['DayOfWeek_Hour'] = df['DayOfWeek'].astype(str) + '_' + df['CRSDepHour'].astype(str)
    df['Speed'] = df['Distance'] / (df['CRSElapsedTime'] + 1e-6)
    return df
df_train = feature_engineer_ultimate(df_train)
df_test = feature_engineer_ultimate(df_test)
tail_number_delay_rate = df_train.groupby('Tail_Number')['ArrDel15'].mean().to_dict()
df_train['tail_number_delay_rate'] = df_train['Tail_Number'].map(tail_number_delay_rate)
df_test['tail_number_delay_rate'] = df_test['Tail_Number'].map(tail_number_delay_rate)
route_flights_per_hour = df_train.groupby(['Route', 'CRSDepHour']).size().to_dict()
df_train['route_flights_per_hour'] = df_train.set_index(['Route', 'CRSDepHour']).index.map(route_flights_per_hour)
df_test['route_flights_per_hour'] = df_test.set_index(['Route', 'CRSDepHour']).index.map(route_flights_per_hour)
df_train.fillna(0, inplace=True)
df_test.fillna(0, inplace=True)
df_airlines.rename(columns={'Code': 'IATA_Code_Marketing_Airline', 'Description': 'AirlineDescription'}, inplace=True)
df_train = pd.merge(df_train, df_airlines, on='IATA_Code_Marketing_Airline', how='left')
df_test = pd.merge(df_test, df_airlines, on='IATA_Code_Marketing_Airline', how='left')
df_train['AirlineDescription'].fillna('Unknown', inplace=True)
df_test['AirlineDescription'].fillna('Unknown', inplace=True)

# --- 2. 최종 피처 선택 및 인코딩 ---
print("--- 자동화된 피처 선택 결과 적용... ---")
# Forward Selection으로 찾은 최적의 피처 조합
best_features = [
    'tail_number_delay_rate', 
    'CRSDepHour', 
    'Season', 
    'day_of_year_sin', 
    'DayOfWeek_sin', 
    'Month_sin'
]
target = 'ArrDel15'
print(f"최종 선택된 피처: {best_features}")

# 범주형 피처 인코딩
categorical_features = [col for col in best_features if df_train[col].dtype == 'object']
for col in categorical_features:
    df_train[col] = df_train[col].astype('category').cat.codes
    df_test[col] = df_test[col].astype('category').cat.codes

X = df_train[best_features]
y = df_train[target]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("--- 데이터 준비 완료 ---")

# --- 3. Optuna를 사용한 베이지안 최적화 (200회) ---
def objective(trial):
    params = {
        'objective': 'binary', 'random_state': 42, 'class_weight': 'balanced',
        'n_estimators': 2000, 'verbosity': -1, 'boosting_type': 'gbdt',
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 500),
        'max_depth': trial.suggest_int('max_depth', 5, 16),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='f1', callbacks=[lgb.early_stopping(100, verbose=False)])
    preds = model.predict(X_val)
    return f1_score(y_val, preds)

print("--- 베이지안 최적화 시작 (200회 시도)... ---")
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=200)

print(f"최적화 완료. 탐색된 최고 F1 Score: {study.best_value:.4f}")
print("최적 하이퍼파라미터:", study.best_params)

# --- 4. 최적 파라미터로 최종 모델 학습 및 평가 ---
print("\n--- 최적 파라미터로 최종 모델 학습 중... ---")
best_params = study.best_params
final_model = lgb.LGBMClassifier(objective='binary', random_state=42, class_weight='balanced', n_estimators=2000, verbosity=-1, **best_params)
final_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='f1', callbacks=[lgb.early_stopping(100, verbose=False)])

y_pred_final = final_model.predict(X_val)
final_f1 = f1_score(y_val, y_pred_final)

print(f"\n--- 최종 모델 검증 데이터 평가 결과 ---")
print(f"F1 Score: {final_f1:.4f}")

# --- 5. 최종 예측 ---
print("\n--- 최종 예측 및 제출 파일 생성 중... ---")
X_test = df_test[best_features]
test_predictions = final_model.predict(X_test)
submission = pd.read_csv('test_submission.csv')
submission['ArrDel15'] = test_predictions
submission.to_csv('submission.csv', index=False)

print("--- 'submission.csv' 파일 생성 완료 ---")
