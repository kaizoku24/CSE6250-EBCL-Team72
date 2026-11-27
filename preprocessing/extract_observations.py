from pathlib import Path
import duckdb
import time

DATA_DIR = Path(r"C:\Projects\healthcare-data\mimiciv\mimic-iv-3.1")
OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")

ICU_DIR = DATA_DIR / "icu"
HOSP_DIR = DATA_DIR / "hosp"

con = duckdb.connect()

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 2")

TEMP_DIR = OUTPUT_DIR / "duckdb_temp"
TEMP_DIR.mkdir(exist_ok=True)

con.execute(f"SET temp_directory = '{TEMP_DIR.as_posix()}'")

#load ventilation cohort

cohort_path = OUTPUT_DIR / "ventilation_cohort.parquet"

con.execute(f"""
    CREATE TABLE cohort AS
    SELECT *
    FROM read_parquet('{cohort_path.as_posix()}')
""")

#unique ICU stays in our cohort

con.execute("""
    CREATE TABLE cohort_stays AS
    SELECT DISTINCT
        subject_id,
        hadm_id,
        stay_id,
        intime,
        outtime
    FROM cohort
""")

#load clinical variable dictionaries

con.execute(f"""
    CREATE TABLE d_items AS
    SELECT *
    FROM read_csv_auto(
        '{(ICU_DIR / "d_items.csv.gz").as_posix()}'
    )
""")

con.execute(f"""
    CREATE TABLE d_labitems AS
    SELECT *
    FROM read_csv_auto(
        '{(HOSP_DIR / "d_labitems.csv.gz").as_posix()}'
    )
""")



chart_types = con.execute("""
    SELECT
        param_type,
        COUNT(*) AS variables
    FROM d_items
    WHERE linksto = 'chartevents'
    GROUP BY param_type
    ORDER BY variables DESC
""").df()

print("\nCHART VARIABLE TYPES")
print("=" * 100)
print(chart_types.to_string(index=False))


chart_categories = con.execute("""
    SELECT
        category,
        COUNT(*) AS variables
    FROM d_items
    WHERE linksto = 'chartevents'
    GROUP BY category
    ORDER BY variables DESC
""").df()

print("\nCHART VARIABLE CATEGORIES")
print("=" * 100)
print(chart_categories.to_string(index=False))


lab_categories = con.execute("""
    SELECT
        category,
        COUNT(*) AS variables
    FROM d_labitems
    GROUP BY category
    ORDER BY variables DESC
""").df()

print("\nLABORATORY VARIABLE CATEGORIES")
print("=" * 100)
print(lab_categories.to_string(index=False))


vital_signs = con.execute("""
    SELECT
        itemid,
        label,
        category,
        unitname,
        param_type
    FROM d_items
    WHERE linksto = 'chartevents'
      AND (
          LOWER(label) LIKE '%heart rate%'
          OR LOWER(label) LIKE '%blood pressure%'
          OR LOWER(label) LIKE '%respiratory rate%'
          OR LOWER(label) LIKE '%temperature%'
          OR LOWER(label) LIKE '%spo2%'
          OR LOWER(label) LIKE '%oxygen saturation%'
      )
    ORDER BY label
""").df()

print("\nCANDIDATE VITAL SIGNS")
print("=" * 100)
print(vital_signs.to_string(index=False))

#select candidate numeric chart variables

con.execute("""
    CREATE TABLE selected_chart_items AS

    SELECT
        itemid,
        label,
        category,
        unitname,
        param_type

    FROM d_items

    WHERE linksto = 'chartevents'

      AND param_type IN (
          'Numeric',
          'Numeric with tag'
      )

      AND category IN (
          'Routine Vital Signs',
          'Respiratory',
          'Cardiovascular',
          'Hemodynamics',
          'Pulmonary',
          'Neurological',
          'Pain/Sedation',
          'GI/GU'
      )
""")

selected_summary = con.execute("""
    SELECT
        category,
        COUNT(*) AS variables

    FROM selected_chart_items

    GROUP BY category

    ORDER BY variables DESC
""").df()

print("\nSELECTED NUMERIC CHART VARIABLES")
print("=" * 100)

print(selected_summary.to_string(index=False))

print(
    "\nTotal selected variables:",
    selected_summary["variables"].sum()
)

#extract chart observations
chart_path = ICU_DIR / "chartevents.csv.gz"

chart_output = OUTPUT_DIR / "chart_observations.parquet"

print("\nEXTRACTING CHART OBSERVATIONS")
print("=" * 100)

print("Reading chartevents.csv.gz ...", flush=True)

start = time.perf_counter()

con.execute(f"""
    COPY (

        SELECT

            c.subject_id,
            c.hadm_id,
            c.stay_id,

            c.charttime AS observation_time,
            c.storetime,

            c.itemid,

            c.valuenum AS value,

            c.valueuom AS unit

        FROM read_csv_auto(
            '{chart_path.as_posix()}'
        ) c

        INNER JOIN cohort_stays s

            ON c.stay_id = s.stay_id
            AND c.subject_id = s.subject_id
            AND c.hadm_id = s.hadm_id

        INNER JOIN selected_chart_items d

            ON c.itemid = d.itemid

        WHERE c.valuenum IS NOT NULL

          AND ISFINITE(c.valuenum)

          AND c.charttime >= s.intime

          AND c.charttime < s.outtime

    )

    TO '{chart_output.as_posix()}'

    (
        FORMAT PARQUET,
        COMPRESSION ZSTD
    )
""")

elapsed = time.perf_counter() - start

print("Chart extraction completed.")

print(f"Elapsed time: {elapsed / 60:.2f} minutes")

print(
    f"Output size: "
    f"{chart_output.stat().st_size / (1024 ** 2):.2f} MB"
)

#extract laboratory observations

lab_path = HOSP_DIR / "labevents.csv.gz"

lab_output = OUTPUT_DIR / "lab_observations.parquet"

print("\nEXTRACTING LABORATORY OBSERVATIONS")
print("=" * 100)

print("Reading labevents.csv.gz ...", flush=True)

start = time.perf_counter()

con.execute(f"""
    COPY (

        SELECT

            l.subject_id,
            l.hadm_id,
            s.stay_id,

            l.charttime AS observation_time,
            l.storetime,

            l.itemid,

            l.valuenum AS value,

            l.valueuom AS unit

        FROM read_csv_auto(
            '{lab_path.as_posix()}'
        ) l

        INNER JOIN cohort_stays s

            ON l.subject_id = s.subject_id
            AND l.hadm_id = s.hadm_id

            AND l.charttime >= s.intime
            AND l.charttime < s.outtime

        INNER JOIN d_labitems d

            ON l.itemid = d.itemid

        WHERE l.valuenum IS NOT NULL

          AND ISFINITE(l.valuenum)

    )

    TO '{lab_output.as_posix()}'

    (
        FORMAT PARQUET,
        COMPRESSION ZSTD
    )
""")

elapsed = time.perf_counter() - start

print("Laboratory extraction completed.")

print(f"Elapsed time: {elapsed / 60:.2f} minutes")

print(
    f"Output size: "
    f"{lab_output.stat().st_size / (1024 ** 2):.2f} MB"
)

# load extracted observations

con.execute(f"""
    CREATE VIEW chart_observations AS

    SELECT *
    FROM read_parquet(
        '{chart_output.as_posix()}'
    )
""")

con.execute(f"""
    CREATE VIEW lab_observations AS

    SELECT *
    FROM read_parquet(
        '{lab_output.as_posix()}'
    )
""")


for source in [
    "chart_observations",
    "lab_observations"
]:

    summary = con.execute(f"""
        SELECT

            COUNT(*) AS observations,

            COUNT(DISTINCT subject_id)
                AS patients,

            COUNT(DISTINCT stay_id)
                AS icu_stays,

            COUNT(DISTINCT itemid)
                AS observed_variables,

            COUNT(*) FILTER (
                WHERE unit IS NULL
            ) AS missing_units,

            COUNT(*) FILTER (
                WHERE storetime IS NULL
            ) AS missing_storetimes

        FROM {source}
    """).df()

    print(f"\nSUMMARY: {source.upper()}")
    print("=" * 100)

    print(summary.T.to_string(header=False))

#most frequently recorded chart variables

chart_frequency = con.execute("""
    SELECT

        c.itemid,
        d.label,
        d.category,

        COUNT(*) AS observations,

        COUNT(DISTINCT c.stay_id)
            AS icu_stays,

        COUNT(DISTINCT c.unit)
            AS distinct_units

    FROM chart_observations c

    INNER JOIN d_items d
        ON c.itemid = d.itemid

    GROUP BY
        c.itemid,
        d.label,
        d.category

    ORDER BY observations DESC

    LIMIT 30
""").df()

print("\nTOP 30 CHART VARIABLES")
print("=" * 100)

print(chart_frequency.to_string(index=False))


#most frequently recorded lab variables

lab_frequency = con.execute("""
    SELECT

        l.itemid,
        d.label,
        d.fluid,
        d.category,

        COUNT(*) AS observations,

        COUNT(DISTINCT l.stay_id)
            AS icu_stays,

        COUNT(DISTINCT l.unit)
            AS distinct_units

    FROM lab_observations l

    INNER JOIN d_labitems d
        ON l.itemid = d.itemid

    GROUP BY
        l.itemid,
        d.label,
        d.fluid,
        d.category

    ORDER BY observations DESC

    LIMIT 30
""").df()

print("\nTOP 30 LABORATORY VARIABLES")
print("=" * 100)

print(lab_frequency.to_string(index=False))

con.close()