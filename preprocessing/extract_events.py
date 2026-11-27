from pathlib import Path
import duckdb

DATA_DIR = Path(r"C:\Projects\healthcare-data\mimiciv\mimic-iv-3.1")

ICU_DIR = DATA_DIR / "icu"
HOSP_DIR = DATA_DIR / "hosp"

OUTPUT_DIR = Path(r"C:\Projects\healthcare-data\processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

con.execute("SET memory_limit = '3GB'")
con.execute("SET threads = 2")

TEMP_DIR = OUTPUT_DIR / "duckdb_temp"
TEMP_DIR.mkdir(exist_ok=True)

con.execute(f"SET temp_directory = '{TEMP_DIR.as_posix()}'")

tables = {
    "d_items": ICU_DIR / "d_items.csv.gz",
    "procedureevents": ICU_DIR / "procedureevents.csv.gz",
    "icustays": ICU_DIR / "icustays.csv.gz",
    "admissions": HOSP_DIR / "admissions.csv.gz",
    "patients": HOSP_DIR / "patients.csv.gz",
}

for name, path in tables.items():

    con.execute(f"""
        CREATE VIEW {name} AS
        SELECT *
        FROM read_csv_auto('{path.as_posix()}')
    """)

ventilation_items = con.execute("""
    SELECT
        itemid,
        label,
        abbreviation,
        linksto,
        category,
        param_type
    FROM d_items
    WHERE
        LOWER(label) LIKE '%ventilat%'
        OR LOWER(label) LIKE '%intubat%'
        OR LOWER(label) LIKE '%extubat%'
        OR LOWER(label) LIKE '%bipap%'
        OR LOWER(label) LIKE '%cpap%'
    ORDER BY linksto, itemid
""").df()

print("\nVENTILATION-RELATED ITEMS")
print("=" * 100)
print(ventilation_items.to_string(index=False))

procedure_counts = con.execute("""
    SELECT
        p.itemid,
        d.label,
        COUNT(*) AS procedure_records,
        COUNT(DISTINCT p.subject_id) AS patients,
        COUNT(DISTINCT p.stay_id) AS icu_stays
    FROM procedureevents p

    INNER JOIN d_items d
        ON p.itemid = d.itemid

    WHERE
        LOWER(d.label) LIKE '%ventilat%'
        OR LOWER(d.label) LIKE '%intubat%'
        OR LOWER(d.label) LIKE '%extubat%'
        OR LOWER(d.label) LIKE '%bipap%'
        OR LOWER(d.label) LIKE '%cpap%'

    GROUP BY p.itemid, d.label

    ORDER BY procedure_records DESC
""").df()

print("\nVENTILATION-RELATED PROCEDURE COUNTS")
print("=" * 100)
print(procedure_counts.to_string(index=False))

procedure_status = con.execute("""
    SELECT
        p.itemid,
        d.label,
        p.statusdescription,
        COUNT(*) AS records
    FROM procedureevents p

    INNER JOIN d_items d
        ON p.itemid = d.itemid

    WHERE
        LOWER(d.label) LIKE '%ventilat%'
        OR LOWER(d.label) LIKE '%intubat%'
        OR LOWER(d.label) LIKE '%extubat%'
        OR LOWER(d.label) LIKE '%bipap%'
        OR LOWER(d.label) LIKE '%cpap%'

    GROUP BY
        p.itemid,
        d.label,
        p.statusdescription

    ORDER BY
        p.itemid,
        records DESC
""").df()

print("\nVENTILATION PROCEDURE STATUS")
print("=" * 100)

print(procedure_status.to_string(index=False))

#  preliminary invasive ventilation cohort

con.execute("""
    CREATE TEMP TABLE ventilation_candidates AS

    SELECT
        p.subject_id,
        p.hadm_id,
        p.stay_id,
        p.itemid,
        p.starttime AS event_time,
        p.endtime,
        p.statusdescription,
        p.orderid,
        p.linkorderid,
        i.intime,
        i.outtime,
        i.los AS total_icu_los,
        a.deathtime,

        DATE_DIFF(
            'second', p.starttime, p.endtime
        ) / 3600.0 AS ventilation_hours,

        DATE_DIFF(
            'second', i.intime, p.starttime
        ) / 3600.0 AS hours_before_event,

        DATE_DIFF(
            'second', p.starttime, i.outtime
        ) / 3600.0 AS hours_after_event

    FROM procedureevents p

    INNER JOIN icustays i
        ON p.stay_id = i.stay_id
        AND p.subject_id = i.subject_id
        AND p.hadm_id = i.hadm_id

    LEFT JOIN admissions a
        ON p.hadm_id = a.hadm_id
        AND p.subject_id = a.subject_id

    WHERE p.itemid = 225792
""")

cohort_summary = con.execute("""
    SELECT
        COUNT(*) AS records,
        COUNT(DISTINCT subject_id) AS patients,
        COUNT(DISTINCT stay_id) AS icu_stays,

        COUNT(*) FILTER (
            WHERE event_time IS NULL
        ) AS missing_starttime,

        COUNT(*) FILTER (
            WHERE endtime IS NULL
        ) AS missing_endtime,

        COUNT(*) FILTER (
            WHERE event_time < intime
        ) AS events_before_icu,

        COUNT(*) FILTER (
            WHERE event_time >= outtime
        ) AS events_after_icu,

        COUNT(*) FILTER (
            WHERE endtime < event_time
        ) AS negative_duration,

        COUNT(*) FILTER (
            WHERE endtime = event_time
        ) AS zero_duration

    FROM ventilation_candidates
""").df()

print("\nPRELIMINARY VENTILATION COHORT")
print("=" * 100)
print(cohort_summary.T.to_string(header=False))

# number of ventilation records per ICU stay

records_per_stay = con.execute("""
    WITH stay_counts AS (
        SELECT
            stay_id,
            COUNT(*) AS ventilation_records

        FROM ventilation_candidates

        GROUP BY stay_id
    )

    SELECT
        ventilation_records,
        COUNT(*) AS number_of_stays

    FROM stay_counts

    GROUP BY ventilation_records

    ORDER BY ventilation_records
""").df()

print("\nVENTILATION RECORDS PER ICU STAY")
print("=" * 100)
print(records_per_stay.to_string(index=False))


# Check duplicate event timestamps
duplicate_summary = con.execute("""
    SELECT
        COUNT(*) AS duplicate_event_groups,
        COALESCE(SUM(n - 1), 0) AS extra_records

    FROM (
        SELECT
            stay_id,
            event_time,
            COUNT(*) AS n

        FROM ventilation_candidates

        GROUP BY stay_id, event_time

        HAVING COUNT(*) > 1
    )
""").df()

print("\nDUPLICATE EVENT TIMESTAMPS")
print("=" * 100)
print(duplicate_summary.to_string(index=False))

# overlapping ventilation procedures

overlap_summary = con.execute("""
    WITH ordered_events AS (

        SELECT
            *,

            MAX(endtime) OVER (
                PARTITION BY stay_id
                ORDER BY event_time, endtime, orderid
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING
            ) AS previous_max_endtime

        FROM ventilation_candidates

        WHERE event_time IS NOT NULL
          AND endtime >= event_time
    ),

    gaps AS (

        SELECT
            DATE_DIFF(
                'second',
                previous_max_endtime,
                event_time
            ) / 3600.0 AS gap_hours

        FROM ordered_events

        WHERE previous_max_endtime IS NOT NULL
    )

    SELECT
        COUNT(*) AS subsequent_records,

        COUNT(*) FILTER (
            WHERE gap_hours < 0
        ) AS overlapping_records,

        COUNT(*) FILTER (
            WHERE gap_hours = 0
        ) AS immediately_contiguous,

        COUNT(*) FILTER (
            WHERE gap_hours > 0
            AND gap_hours <= 1
        ) AS gap_under_one_hour,

        COUNT(*) FILTER (
            WHERE gap_hours > 1
            AND gap_hours <= 6
        ) AS gap_one_to_six_hours,

        COUNT(*) FILTER (
            WHERE gap_hours > 6
        ) AS gap_over_six_hours

    FROM gaps
""").df()

print("\nVENTILATION PROCEDURE OVERLAPS")
print("=" * 100)
print(overlap_summary.T.to_string(header=False))


# alternative LOS definitions

los_summary = con.execute("""
    SELECT
        COUNT(*) AS eligible_records,

        ROUND(AVG(total_icu_los), 2)
            AS mean_total_los_days,

        ROUND(MEDIAN(total_icu_los), 2)
            AS median_total_los_days,

        ROUND(AVG(hours_after_event / 24), 2)
            AS mean_remaining_los_days,

        ROUND(MEDIAN(hours_after_event / 24), 2)
            AS median_remaining_los_days,

        ROUND(
            100.0 * AVG(
                CAST(total_icu_los > 3 AS INTEGER)
            ), 2
        ) AS total_los_over_3_pct,

        ROUND(
            100.0 * AVG(
                CAST(hours_after_event > 72 AS INTEGER)
            ), 2
        ) AS remaining_los_over_3_pct,

        ROUND(
            100.0 * AVG(
                CASE
                    WHEN deathtime >= intime
                     AND deathtime <= outtime
                    THEN 1
                    ELSE 0
                END
            ), 2
        ) AS icu_mortality_pct

    FROM ventilation_candidates

    WHERE event_time >= intime
      AND event_time < outtime
      AND total_icu_los IS NOT NULL
""").df()

print("\nLENGTH OF STAY AND MORTALITY")
print("=" * 100)
print(los_summary.T.to_string(header=False))

#  consolidate ventilation episodes

con.execute("""
    CREATE TEMP TABLE ventilation_episodes AS

    WITH ordered AS (

        SELECT
            *,

            MAX(endtime) OVER (
                PARTITION BY stay_id
                ORDER BY event_time, endtime, orderid
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND 1 PRECEDING
            ) AS previous_max_endtime

        FROM ventilation_candidates

        WHERE event_time IS NOT NULL
          AND endtime IS NOT NULL
          AND endtime > event_time
    ),

    episode_flags AS (

        SELECT
            *,

            CASE
                WHEN previous_max_endtime IS NULL
                    THEN 1

                WHEN event_time > previous_max_endtime
                    THEN 1

                ELSE 0

            END AS new_episode

        FROM ordered
    ),

    episode_groups AS (

        SELECT
            *,

            SUM(new_episode) OVER (
                PARTITION BY stay_id
                ORDER BY event_time, endtime, orderid
                ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
            ) AS episode_number

        FROM episode_flags
    )

    SELECT
        subject_id,
        hadm_id,
        stay_id,
        episode_number,

        MIN(event_time) AS event_time,
        MAX(endtime) AS ventilation_endtime,

        MIN(intime) AS intime,
        MAX(outtime) AS outtime,

        MAX(total_icu_los) AS total_icu_los,
        MAX(deathtime) AS deathtime,

        COUNT(*) AS source_records

    FROM episode_groups

    GROUP BY
        subject_id,
        hadm_id,
        stay_id,
        episode_number
""")

# construct event cohort and outcome labels

con.execute("""
    CREATE TEMP TABLE event_cohort AS

    SELECT

        ROW_NUMBER() OVER (
            ORDER BY subject_id, stay_id, event_time
        ) AS event_id,

        subject_id,
        hadm_id,
        stay_id,
        episode_number,

        event_time,
        ventilation_endtime,

        intime,
        outtime,

        source_records,

        total_icu_los,

        EPOCH(outtime - event_time)
            / 86400.0 AS remaining_icu_los,

        EPOCH(event_time - intime)
            / 3600.0 AS hours_before_event,

        EPOCH(ventilation_endtime - event_time)
            / 3600.0 AS ventilation_hours,

        CASE
            WHEN outtime - event_time > INTERVAL '3 days'
            THEN 1
            ELSE 0
        END AS los_label,

        CASE
            WHEN total_icu_los > 3
            THEN 1
            ELSE 0
        END AS total_los_label,

        CASE
            WHEN deathtime >= intime
             AND deathtime <= outtime
            THEN 1
            ELSE 0
        END AS mortality_label

    FROM ventilation_episodes

    WHERE event_time >= intime
      AND event_time < outtime
      AND total_icu_los IS NOT NULL
""")

# cohort summary

summary = con.execute("""
    SELECT
        COUNT(*) AS ventilation_events,

        COUNT(DISTINCT subject_id)
            AS unique_patients,

        COUNT(DISTINCT hadm_id)
            AS hospital_admissions,

        COUNT(DISTINCT stay_id)
            AS icu_stays,

        SUM(source_records)
            AS original_procedure_records,

        SUM(source_records - 1)
            AS consolidated_records,

        ROUND(AVG(total_icu_los), 2)
            AS mean_total_los,

        ROUND(AVG(remaining_icu_los), 2)
            AS mean_remaining_los,

        ROUND(MEDIAN(remaining_icu_los), 2)
            AS median_remaining_los,

        ROUND(100.0 * AVG(los_label), 2)
            AS positive_los_pct,

        ROUND(100.0 * AVG(total_los_label), 2)
            AS positive_total_los_pct,

        ROUND(100.0 * AVG(mortality_label), 2)
            AS mortality_pct

    FROM event_cohort
""").df()

print("\nCLEANED VENTILATION COHORT")
print("=" * 100)
print(summary.T.to_string(header=False))

# validate event cohort

validation = con.execute("""
    SELECT

        COUNT(*) FILTER (
            WHERE event_time < intime
               OR event_time >= outtime
        ) AS invalid_event_times,

        COUNT(*) FILTER (
            WHERE remaining_icu_los <= 0
        ) AS invalid_remaining_los,

        COUNT(*) FILTER (
            WHERE ventilation_hours <= 0
        ) AS invalid_ventilation_duration,

        COUNT(*) - COUNT(DISTINCT event_id)
            AS duplicate_event_ids,

        COUNT(*) FILTER (
            WHERE los_label NOT IN (0, 1)
               OR los_label IS NULL
        ) AS invalid_los_labels

    FROM event_cohort
""").df()

print("\nCOHORT VALIDATION")
print("=" * 100)
print(validation.T.to_string(header=False))

assert (validation.iloc[0] == 0).all(), \
    "Cohort validation failed"


output_path = OUTPUT_DIR / "ventilation_cohort.parquet"

con.execute(f"""
    COPY (
        SELECT *
        FROM event_cohort
        ORDER BY event_id
    )

    TO '{output_path.as_posix()}'

    (FORMAT PARQUET, COMPRESSION ZSTD)
""")

print("\nCOHORT SAVED")
print("=" * 100)

print(f"Location: {output_path}")

print(
    f"File size: "
    f"{output_path.stat().st_size / (1024 ** 2):.2f} MB"
)

con.close()