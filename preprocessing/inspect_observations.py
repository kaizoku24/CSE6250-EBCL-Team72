from pathlib import Path
import duckdb


OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")
DATA_DIR = Path(r"C:\Projects\healthcare-data\mimiciv\mimic-iv-3.1")

con = duckdb.connect()

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 2")

temp_dir = OUTPUT_DIR / "duckdb_temp"

con.execute(
    f"SET temp_directory = '{temp_dir.as_posix()}'"
)

# load datasets

for name in [
    "chart_observations",
    "lab_observations",
    "patient_splits"
]:
    path = OUTPUT_DIR / f"{name}.parquet"

    con.execute(f"""
        CREATE VIEW {name} AS
        SELECT *
        FROM read_parquet('{path.as_posix()}')
    """)


for name, folder in [
    ("d_items", "icu"),
    ("d_labitems", "hosp")
]:
    path = DATA_DIR / folder / f"{name}.csv.gz"

    con.execute(f"""
        CREATE VIEW {name} AS
        SELECT *
        FROM read_csv_auto('{path.as_posix()}')
    """)

# combine training observations

con.execute("""
    CREATE VIEW training_observations AS

    SELECT
        'chart' AS source,
        o.*,
        d.label

    FROM chart_observations o

    INNER JOIN patient_splits p
        ON o.subject_id = p.subject_id

    INNER JOIN d_items d
        ON o.itemid = d.itemid

    WHERE p.split = 'train'

    UNION ALL

    SELECT
        'lab' AS source,
        o.*,
        d.label

    FROM lab_observations o

    INNER JOIN patient_splits p
        ON o.subject_id = p.subject_id

    INNER JOIN d_labitems d
        ON o.itemid = d.itemid

    WHERE p.split = 'train'
""")

#variable-level statistics

print("\nCALCULATING VARIABLE STATISTICS", flush=True)

stats = con.execute("""
    SELECT

        source,
        itemid,
        label,

        COUNT(*) AS observations,

        COUNT(DISTINCT subject_id)
            AS patients,

        COUNT(DISTINCT unit)
            AS distinct_units,

        COUNT(*) FILTER (
            WHERE unit IS NULL
        ) AS missing_units,

        MIN(value) AS minimum,

        APPROX_QUANTILE(value, 0.01)
            AS p01,

        APPROX_QUANTILE(value, 0.50)
            AS median,

        APPROX_QUANTILE(value, 0.99)
            AS p99,

        MAX(value) AS maximum,

        AVG(value) AS mean,

        STDDEV_SAMP(value) AS std

    FROM training_observations

    GROUP BY source, itemid, label

    ORDER BY observations DESC
""").df()

print("\nTOP 30 VARIABLE STATISTICS")
print("=" * 100)

print(
    stats.head(30).round(3).to_string(index=False)
)

#investigate variables with multiple units

multi_unit = stats[
    stats["distinct_units"] > 1
]

print("\nVARIABLES WITH MULTIPLE UNITS")
print("=" * 100)

print(
    multi_unit[
        [
            "source",
            "itemid",
            "label",
            "observations",
            "distinct_units"
        ]
    ].to_string(index=False)
)

#inspect actual units

unit_summary = con.execute("""
    SELECT

        source,
        itemid,
        label,
        unit,

        COUNT(*) AS observations,

        MIN(value) AS minimum,
        MEDIAN(value) AS median,
        MAX(value) AS maximum

    FROM training_observations

    GROUP BY source, itemid, label, unit

    ORDER BY source, itemid, observations DESC
""").df()

# investigate documentation delays

delay_summary = con.execute("""
    SELECT

        source,

        COUNT(*) AS observations,

        COUNT(*) FILTER (
            WHERE storetime IS NULL
        ) AS missing_storetime,

        COUNT(*) FILTER (
            WHERE storetime < observation_time
        ) AS negative_delay,

        COUNT(*) FILTER (
            WHERE storetime >
                observation_time + INTERVAL '1 hour'
        ) AS delayed_over_one_hour,

        COUNT(*) FILTER (
            WHERE storetime >
                observation_time + INTERVAL '24 hours'
        ) AS delayed_over_24_hours

    FROM training_observations

    GROUP BY source
""").df()

print("\nDOCUMENTATION DELAYS")
print("=" * 100)

print(delay_summary.to_string(index=False))



stats.to_csv(
    OUTPUT_DIR / "variable_statistics.csv",
    index=False
)

unit_summary.to_csv(
    OUTPUT_DIR / "variable_units.csv",
    index=False
)

print("\nVariable statistics saved.")

con.close()