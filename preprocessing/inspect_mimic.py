from pathlib import Path
import duckdb

DATA_DIR = Path(r"C:\Projects\healthcare-data\mimiciv\mimic-iv-3.1")

HOSP_DIR = DATA_DIR / "hosp"
ICU_DIR = DATA_DIR / "icu"

OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


con = duckdb.connect()

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 2")

# Temporary storage for large queries
TEMP_DIR = OUTPUT_DIR / "duckdb_temp"
TEMP_DIR.mkdir(exist_ok=True)

con.execute(f"SET temp_directory = '{TEMP_DIR.as_posix()}'")

tables = {
    "patients": HOSP_DIR / "patients.csv.gz",
    "admissions": HOSP_DIR / "admissions.csv.gz",
    "icustays": ICU_DIR / "icustays.csv.gz",
    "procedureevents": ICU_DIR / "procedureevents.csv.gz",
    "chartevents": ICU_DIR / "chartevents.csv.gz",
    "d_items": ICU_DIR / "d_items.csv.gz",
    "labevents": HOSP_DIR / "labevents.csv.gz",
    "d_labitems": HOSP_DIR / "d_labitems.csv.gz",
}

print("\nFILE AVAILABILITY")
print("=" * 70)

for name, path in tables.items():

    if not path.exists():
        raise FileNotFoundError(path)

    size_mb = path.stat().st_size / (1024 ** 2)

    print(f"{name:<20} {size_mb:>10.2f} MB")


for name, path in tables.items():

    print("\n" + "=" * 70)
    print(f"TABLE: {name}")
    print("=" * 70)

    query = f"""
        DESCRIBE
        SELECT *
        FROM read_csv_auto('{path.as_posix()}')
    """

    schema = con.execute(query).df()

    print(
        schema[["column_name", "column_type"]]
        .to_string(index=False)
    )


small_tables = [
    "patients",
    "admissions",
    "icustays",
    "procedureevents",
    "d_items",
    "d_labitems",
]

print("\n" + "=" * 70)
print("TABLE RECORD COUNTS")
print("=" * 70)

for name in small_tables:

    path = tables[name]

    count = con.execute(f"""
        SELECT COUNT(*)
        FROM read_csv_auto('{path.as_posix()}')
    """).fetchone()[0]

    print(f"{name:<20} {count:>12,}")

con.close()