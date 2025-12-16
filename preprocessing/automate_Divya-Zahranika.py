# Import libraries
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    df = pd.read_csv(path)
    # menghapus spasi awal pada nama kolom
    df.columns = df.columns.str.strip()
    return df

def preprocessing_data(df): 
    # Hapus Missing Values
    df = df.dropna()

    # Hapus Duplikasi Data
    df = df.drop_duplicates()

    # Encoding 
    le = LabelEncoder()
    df['education'] = le.fit_transform(df['education']) 
    df['self_employed'] = le.fit_transform(df['self_employed'])
    df['loan_status'] = le.fit_transform(df['loan_status'])

    
    # Feature Engineering (Total Aset)
    df['total_assets'] = (df['residential_assets_value'] + 
                          df['commercial_assets_value'] + 
                          df['luxury_assets_value'] + 
                          df['bank_asset_value'])
    
    # Feature Selection (selected fitur + target)
    selected_columns = [
        'no_of_dependents', 
        'education', 
        'self_employed', 
        'income_annum', 
        'loan_amount', 
        'loan_term', 
        'cibil_score', 
        'total_assets', 
        'loan_status'   
    ]
    
    # Mengembalikan dataframe bersih 
    df_clean = df[selected_columns].copy()
    
    return df_clean

def save_data(df, output_path):
    """
    Menyimpan data yang sudah bersih ke folder processed
    """
    df.to_csv(output_path, index=False)
    print(f"Data berhasil diproses dan disimpan di: {output_path}")

if __name__ == "__main__":
    
# 1. Cari lokasi script ini (file .py ada di folder 'preprocessing')
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. Mundur satu langkah ke folder project (Eksperimen_SML_Divya-Zahranika)
    project_root = os.path.dirname(script_dir)

    # 3. Definisikan path input dan output secara absolut
    input_csv = os.path.join(project_root, 'loan_approval_dataset_raw', 'loan_approval_dataset.csv')
    output_csv = os.path.join(script_dir, 'loan_approval_dataset_preprocessing', 'loan_data_clean.csv')

    # Debugging: Print path biar yakin
    print(f"Mencari dataset di: {input_csv}")
    
    try:
        data = load_data(input_csv)
        clean_data = preprocessing_data(data)
        save_data(clean_data, output_csv)
        print("Selesai!")
    except Exception as e:
        print(f"Terjadi error: {e}")