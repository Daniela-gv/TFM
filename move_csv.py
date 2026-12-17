from pathlib import Path

# Carpeta on hi ha els CSV (canvia-la per la teva)
origen = Path(r"C:\Users\danie\Documents\CSIC\TFM\csv_files")
final  = Path(r"C:\Users\danie\Documents\CSIC\TFM\new_database")

for csv in list(origen.glob("*.csv")):
    carpeta = final / csv.stem          # mateix nom sense .csv
    carpeta.mkdir(exist_ok=True)         # la crea si no existeix
    csv.replace(carpeta / csv.name)      # mou i sobreescriu si ja existeix
    print(f"Mogut: {csv.name} -> {carpeta.name}\\")