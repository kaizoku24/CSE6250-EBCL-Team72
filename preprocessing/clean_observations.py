from pathlib import Path
import duckdb

OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")

MIN_PATIENTS = 100

con = duckdb.connect()

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")

temp_dir = OUTPUT_DIR / "duckdb_temp"

con.execute(
    f"SET temp_directory = '{temp_dir.as_posix()}'"
)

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

#combine both sources

con.execute("""
    CREATE VIEW observations AS

    SELECT 'chart' AS source, *
    FROM chart_observations

    UNION ALL

    SELECT 'lab' AS source, *
    FROM lab_observations
""")

# feature selection

con.execute(f"""
    CREATE TABLE selected_features AS

    SELECT
        o.source,
        o.itemid,

        COUNT(*) AS observations,

        COUNT(DISTINCT o.subject_id)
            AS patients

    FROM observations o

    INNER JOIN patient_splits p
        ON o.subject_id = p.subject_id

    WHERE p.split = 'train'

      AND NOT (
          o.source = 'chart'

          AND o.itemid IN (
              223873,
              223874,
              223875,
              223876
          )
      )

    GROUP BY o.source, o.itemid

    HAVING COUNT(DISTINCT o.subject_id)
        >= {MIN_PATIENTS}
""")

print("\nSELECTED FEATURES")

print(con.execute("""
    SELECT
        source,
        COUNT(*) AS features

    FROM selected_features

    GROUP BY source
""").df().to_string(index=False))

# determine dominant measurement units

con.execute("""
    CREATE TABLE dominant_units AS

    WITH unit_counts AS (

        SELECT
            o.source,
            o.itemid,

            NULLIF(
                LOWER(TRIM(o.unit)), ''
            ) AS unit,

            COUNT(*) AS observations

        FROM observations o

        INNER JOIN patient_splits p
            ON o.subject_id = p.subject_id

        INNER JOIN selected_features f
            ON o.source = f.source
            AND o.itemid = f.itemid

        WHERE p.split = 'train'

        GROUP BY
            o.source,
            o.itemid,
            NULLIF(LOWER(TRIM(o.unit)), '')
    ),

    ranked AS (

        SELECT *,

            ROW_NUMBER() OVER (
                PARTITION BY source, itemid

                ORDER BY
                    observations DESC,
                    unit ASC NULLS LAST

            ) AS unit_rank

        FROM unit_counts
    )

    SELECT
        source,
        itemid,
        unit

    FROM ranked

    WHERE unit_rank = 1
""")

con.execute("""
    CREATE VIEW unit_cleaned AS

    SELECT o.*

    FROM observations o

    INNER JOIN dominant_units u
        ON o.source = u.source
        AND o.itemid = u.itemid

    WHERE NULLIF(
        LOWER(TRIM(o.unit)), ''
    ) IS NOT DISTINCT FROM u.unit
""")



bounds = [

    # Heart rate
    (220045, 0, 350),

    # Respiratory rate
    (220210, 0, 150),

    # Oxygen saturation
    (220277, 0, 100),

    # Non-invasive blood pressure
    (220179, 0, 350),
    (220180, 0, 250),
    (220181, 0, 300),

    # Arterial blood pressure
    (220050, 0, 350),
    (220051, 0, 250),
    (220052, 0, 300),

    # Temperature
    (223761, 70, 120),
    (223762, 21, 49),

    # PEEP
    (220339, 0, 60),

    # Tidal volume
    (224684, 0, 3000),
    (224685, 0, 3000),
    (224686, 0, 3000),

    # Respiratory rate variants
    (224688, 0, 150),
    (224689, 0, 150),
    (224690, 0, 150)
]

con.execute("""
    CREATE TABLE physiological_bounds (
        itemid BIGINT,
        lower_bound DOUBLE,
        upper_bound DOUBLE
    )
""")

con.executemany(
    """
    INSERT INTO physiological_bounds
    VALUES (?, ?, ?)
    """,
    bounds
)

con.execute("""
    CREATE VIEW bounded_observations AS

    SELECT o.*

    FROM unit_cleaned o

    LEFT JOIN physiological_bounds b

        ON o.source = 'chart'
        AND o.itemid = b.itemid

    WHERE b.itemid IS NULL

       OR o.value BETWEEN
          b.lower_bound AND b.upper_bound
""")

# training-only clipping thresholds

print(
    "\nCALCULATING CLIPPING THRESHOLDS",
    flush=True
)

con.execute("""
    CREATE TABLE clipping_thresholds AS

    SELECT
        o.source,
        o.itemid,

        APPROX_QUANTILE(
            o.value, 0.001
        ) AS lower_clip,

        APPROX_QUANTILE(
            o.value, 0.999
        ) AS upper_clip

    FROM bounded_observations o

    INNER JOIN patient_splits p
        ON o.subject_id = p.subject_id

    WHERE p.split = 'train'

    GROUP BY o.source, o.itemid
""")

con.execute("""
    CREATE VIEW clipped_observations AS

    SELECT

        o.* EXCLUDE (value),

        LEAST(
            GREATEST(
                o.value,
                c.lower_clip
            ),
            c.upper_clip
        ) AS value

    FROM bounded_observations o

    INNER JOIN clipping_thresholds c
        ON o.source = c.source
        AND o.itemid = c.itemid
""")

# training-only normalization statistics=

print(
    "\nCALCULATING NORMALIZATION STATISTICS",
    flush=True
)

con.execute(f"""
    CREATE TABLE normalization_stats AS

    SELECT

        o.source,
        o.itemid,

        COUNT(*) AS observations,

        COUNT(DISTINCT o.subject_id)
            AS patients,

        AVG(o.value) AS mean,

        STDDEV_SAMP(o.value) AS std

    FROM clipped_observations o

    INNER JOIN patient_splits p
        ON o.subject_id = p.subject_id

    WHERE p.split = 'train'

    GROUP BY o.source, o.itemid

    HAVING STDDEV_SAMP(o.value) > 0

       AND ISFINITE(STDDEV_SAMP(o.value))

       AND COUNT(DISTINCT o.subject_id)
           >= {MIN_PATIENTS}
""")

print("\nTOP 20 CLEANED VARIABLE STATISTICS")

print(con.execute("""
    SELECT *

    FROM normalization_stats

    ORDER BY observations DESC

    LIMIT 20
""").df().round(3).to_string(index=False))

# feature vocabulary

con.execute("""
    CREATE TABLE feature_map AS

    SELECT

        source,
        itemid,

        ROW_NUMBER() OVER (
            ORDER BY source, itemid
        ) - 1 AS feature_id,

        observations,
        patients,
        mean,
        std

    FROM normalization_stats
""")

n_features = con.execute("""
    SELECT COUNT(*)
    FROM feature_map
""").fetchone()[0]

print("\nFINAL FEATURE COUNT:", n_features)

# normalize and save observations

clean_output = (
    OUTPUT_DIR / "clean_observations.parquet"
)

print(
    "\nSAVING CLEANED OBSERVATIONS",
    flush=True
)

con.execute(f"""
    COPY (

        SELECT DISTINCT

            o.subject_id,
            o.hadm_id,
            o.stay_id,

            o.observation_time,
            o.storetime,

            CAST(f.feature_id AS INTEGER)
                AS feature_id,

            CAST(
                (o.value - f.mean) / f.std
                AS FLOAT
            ) AS value,

            p.split

        FROM clipped_observations o

        INNER JOIN feature_map f
            ON o.source = f.source
            AND o.itemid = f.itemid

        INNER JOIN patient_splits p
            ON o.subject_id = p.subject_id

    )

    TO '{clean_output.as_posix()}'

    (
        FORMAT PARQUET,
        COMPRESSION ZSTD
    )
""")

feature_output = OUTPUT_DIR / "feature_map.parquet"

con.execute(f"""
    COPY feature_map

    TO '{feature_output.as_posix()}'

    (FORMAT PARQUET)
""")

# Save cleaning parameters for reproducibility

for table in [
    "dominant_units",
    "clipping_thresholds",
    "physiological_bounds"
]:
    path = OUTPUT_DIR / f"{table}.parquet"

    con.execute(f"""
        COPY {table}
        TO '{path.as_posix()}'
        (FORMAT PARQUET)
    """)

print("\nCleaned observations saved.")

print(
    f"File size: "
    f"{clean_output.stat().st_size / 1024**2:.2f} MB"
)

# final validation

con.execute(f"""
    CREATE VIEW clean_observations AS

    SELECT *

    FROM read_parquet(
        '{clean_output.as_posix()}'
    )
""")

print("\nCLEANED DATA SUMMARY")

print(con.execute("""
    SELECT

        split,

        COUNT(*) AS observations,

        COUNT(DISTINCT subject_id)
            AS patients,

        COUNT(DISTINCT stay_id)
            AS icu_stays,

        COUNT(DISTINCT feature_id)
            AS features,

        COUNT(*) FILTER (
            WHERE value IS NULL
            OR NOT ISFINITE(value)
        ) AS invalid_values

    FROM clean_observations

    GROUP BY split

    ORDER BY split
""").df().to_string(index=False))


print("\nNORMALIZATION CHECK")

print(con.execute("""
    SELECT

        feature_id,

        COUNT(*) AS observations,

        AVG(value) AS mean,

        STDDEV_SAMP(value) AS std,

        MIN(value) AS minimum,

        MAX(value) AS maximum

    FROM clean_observations

    WHERE split = 'train'

    GROUP BY feature_id

    ORDER BY observations DESC

    LIMIT 20
""").df().round(4).to_string(index=False))

con.close()