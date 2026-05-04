import fastf1
import pandas as pd
import os

fastf1.Cache.enable_cache('data/cache')

def get_stints_for_race(year, grand_prix):
    """Loads a single race and extracts the stints."""
    try:
        session = fastf1.get_session(year, grand_prix, 'R')
        session.load(telemetry=False, weather=False, messages=False)  # Skip heavy data
        laps = session.laps
        
        stint_data = []
        drivers = pd.unique(laps['Driver'])
        
        for driver in drivers:
            driver_laps = laps[laps['Driver'] == driver]
            
            # Group by 'Stint'
            grouped = driver_laps.groupby('Stint')
            
            for stint, stint_df in grouped:
                compound = stint_df['Compound'].iloc[0]
                start_lap = stint_df['LapNumber'].min()
                end_lap = stint_df['LapNumber'].max()
                
                row = {
                    "Year": year,
                    "Race": grand_prix,
                    "Driver": driver,
                    "Stint": stint,
                    "Compound": compound,
                    "StartLap": start_lap,
                    "EndLap": end_lap
                }
                
                stint_data.append(row)
            
        return stint_data
        
    except Exception as e:
        print(f"Skipping {year} {grand_prix} due to error: {e}")
        return []


if __name__ == "__main__":
    years = [2022, 2023]
    all_stints = []
    
    for year in years:
        print(f"\n--- Fetching Schedule for {year} ---")
        try:
            schedule = fastf1.get_event_schedule(year)
        except Exception as e:
            print(f"Failed to fetch schedule for {year}: {e}. Stopping collection.")
            break
        
        for _, event in schedule.iterrows():
            if event['EventFormat'] != 'testing':
                race_name = event['EventName']
                print(f"Loading {year} - {race_name}...")
                
                try:
                    race_stints = get_stints_for_race(year, race_name)
                    all_stints.extend(race_stints)
                except Exception as e:
                    print(f"Rate limit hit or error on {race_name}: {e}. Stopping.")
                    break
    
    os.makedirs('data/historical', exist_ok=True)
    
    if all_stints:
        print(f"Exporting {len(all_stints)} stints to CSV...")
        df = pd.DataFrame(all_stints)
        df.to_csv('data/historical/stints.csv', index=False)
        print("Done!")
    else:
        print("No data collected to export.")