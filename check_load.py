from src.data_processing import load_processed_data

t, v, te, enc = load_processed_data("default")
print(f"Train:{len(t)} Val:{len(v)} Test:{len(te)} Labels:{enc.num_labels}")
print(f"Label shape: {t[0]['labels'].shape}")
print(f"Label sum: {t[0]['labels'].sum()}")
