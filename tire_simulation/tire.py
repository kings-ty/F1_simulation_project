import fastf1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

fastf1.Cache.enable_cache('Cache')

def explore_f1_session_data():
    """F1 session data exploration example."""
    print("🏎️ F1 2024 바레인 GP 데이터 로딩 중...")
    print("=" * 60)

    session = fastf1.get_session(2024, 'Bahrain', 'R')
    session.load()

    print("✅ 데이터 로드 완료!\n")
    print("📊 세션 기본 정보:")
    print(f"   - 이벤트: {session.event['EventName']}")
    print(f"   - 날짜: {session.date}")
    print(f"   - 세션 타입: {session.session_info['Type']}")
    print(f"   - 날씨: {session.weather_data.iloc[0]['AirTemp']}°C")
    print()
    laps = session.laps
    telemtry = session.car_data
    print("📈 랩 데이터 (session.laps) 구조:")
    print(f"   - 총 랩 수: {len(laps)}")
    print(f"   - 데이터 타입: {type(laps)}")
    print(f"   - 형태: {laps.shape}")
    print()

    print("🗂️ 랩 데이터 컬럼들:")
    for i, col in enumerate(laps.columns):
        print(f"   {i:2d}. {col}")
    print()
    
    print("🔍 랩 데이터 샘플 (처음 3개):")
    print(laps[['Driver', 'LapNumber', 'LapTime', 'Compound', 'TyreLife']].head(3))
    print()
    
    #==============
    # 3. Telemetry Data
    #==============
    print("📡 Telemetry data structure:")

    vestrappen_laps = laps.pick_driver('VER')
    if len(vestrappen_laps) > 0:
        first_lap = vestrappen_laps.iloc[0]
        telemtry = first_lap.get_telemetry()

        print(f"  - Total telemetry points: {len(telemtry)}")
        print(f"  - Data type: {type(telemtry)}")
        print(f"  - Shape: {telemtry.shape}")
        print()

        print("🗂️ Telemetry data columns:")
        for i, col in enumerate(telemtry.columns):
            print(f"   {i:2d}. {col}")
        print()

        print("🔍 Telemetry data sample (first 3 rows) :")
        sample_columns = ['Time', 'Speed', 'RPM', 'Throttle', 'Brake', 'nGear', 'DRS']
        available_columns = [col for col in sample_columns if col in telemtry.columns]
        print(telemtry[available_columns].head())
        print()

    #==============
    # 4. Plotting Telemetry Data
    #==============
    print("🏆 드라이버별 기본 통계:")
    driver_stats = []

    for driver in laps['Driver'].unique():
        if pd.isna(driver): continue

        driver_laps = laps[laps['Driver'] == driver]
        valid_times = driver_laps.dropna(subset=['LapTime'])

        if len(valid_times) > 0:
            avg_time = valid_times['LapTime'].mean()
            best_time = valid_times['LapTime'].min()
            total_laps = len(driver_laps)

            driver_stats.append({
                'Driver': driver,
                'Total_Laps': total_laps,
                'Best_LapTime': best_time.total_seconds(),
                'Avg_LapTime': avg_time.total_seconds()
            })
    driver_df = pd.DataFrame(driver_stats)
    driver_df = driver_df.sort_values('Best_LapTime')
    print(driver_df.head(10))
    print()

    #==============
    # 5. Plotting Telemetry Data
    #==============

    print("🛞 Timer Stratgic analysis")

    tire_usage = laps.groupby(['Driver', 'Compound']).size().unstack(fill_value=0)
    print("driver per compound tire usage")
    print(tire_usage.head())
    print()

    #==============
    # 6. Plotting Tire Usage
    #==============
    print("🔧 데이터 접근 유용한 메서드들:")
    print("   - laps.pick_driver('VER')           # 특정 드라이버")
    print("   - laps.pick_fastest()               # 가장 빠른 랩")
    print("   - laps.pick_compound('SOFT')        # 특정 타이어")
    print("   - lap.get_telemetry()               # 랩별 텔레메트리")
    print("   - lap.get_car_data()                # 차량 데이터")
    print("   - session.weather_data              # 날씨 데이터")
    print("   - session.track_status              # 트랙 상태")
    print()
    
    return session, laps

if __name__ == "__main__":
    try:
        session, laps, telemtry = explore_f1_session_data()