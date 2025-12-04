import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_dataset(train_path, test_path, rul_path):
    
    train_df = pd.read_csv(train_path, sep="\s+", header=None)
    test_df = pd.read_csv(test_path, sep="\s+", header=None)
    rul_df = pd.read_csv(rul_path, sep="\s+", header=None)

  
    train_df = train_df.dropna(axis=1, how='all')
    test_df = test_df.dropna(axis=1, how='all')

    train_df = train_df.fillna(train_df.mean())
    test_df = test_df.fillna(test_df.mean())

    return train_df, test_df, rul_df

def preprocess(train_path, test_path, rul_path):
    train_df, test_df, rul_df = load_dataset(train_path, test_path, rul_path)

    sensor_cols = train_df.columns[2:]

    
    scaler = MinMaxScaler()
    train_df[sensor_cols] = scaler.fit_transform(train_df[sensor_cols])
    test_df[sensor_cols] = scaler.transform(test_df[sensor_cols])

    
    train_df['RUL'] = 0
    for engine_id in train_df[0].unique():
        engine_mask = train_df[0] == engine_id
        max_cycle = train_df.loc[engine_mask, 1].max()
        final_rul = rul_df.iloc[engine_id - 1, 0]  
        train_df.loc[engine_mask, 'RUL'] = final_rul + max_cycle - train_df.loc[engine_mask, 1]

    
    train_df['RUL'] = train_df['RUL'] / train_df['RUL'].max()

    return train_df, test_df, scaler

