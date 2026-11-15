
import csv
import random
import os
import math
import pandas as pd

random.seed(42)

# ==========================================
# 1. DISTRICT RIVERS AND THRESHOLDS
# ==========================================

district_rivers = {
    "Thiruvananthapuram": {
        "Neyyar": 5.0,
        "Karamana": 4.8,
        "Vamanapuram": 4.5
    },
    "Kollam": {
        "Kallada": 5.0,
        "Ithikkara": 4.7,
        "Achankovil": 5.0
    },
    "Pathanamthitta": {
        "Pamba": 5.0,
        "Achankovil": 5.0,
        "Manimala": 4.8
    },
    "Alappuzha": {
        "Pamba": 5.0,
        "Achankovil": 5.0,
        "Manimala": 4.8
    },
    "Kottayam": {
        "Meenachil": 4.8,
        "Manimala": 4.8,
        "Muvattupuzha": 5.0
    },
    "Idukki": {
        "Periyar": 5.5,
        "Pambar": 4.5,
        "Muvattupuzha": 5.0
    },
    "Ernakulam": {
        "Periyar": 5.5,
        "Muvattupuzha": 5.0,
        "Chalakudy": 5.0
    },
    "Thrissur": {
        "Chalakudy": 5.0,
        "Karuvannur": 4.8,
        "Keecheri": 4.5
    },
    "Palakkad": {
        "Bharathapuzha": 5.5,
        "Bhavani": 5.0,
        "Chittur": 4.8
    },
    "Malappuram": {
        "Chaliyar": 5.5,
        "Kadalundi": 4.8,
        "Bharathapuzha": 5.5
    },
    "Kozhikode": {
        "Chaliyar": 5.5,
        "Kallayi": 4.5,
        "Korapuzha": 4.8
    },
    "Wayanad": {
        "Kabani": 5.0,
        "Chaliyar": 5.5,
        "Baveli": 4.8
    },
    "Kannur": {
        "Valapattanam": 5.0,
        "Kuppam": 4.8,
        "Anjarakandi": 4.8
    },
    "Kasaragod": {
        "Chandragiri": 5.0,
        "Manjeswaram": 4.5
    }
}


# ==========================================
# 2. SETTINGS
# ==========================================

RECORDS_PER_DISTRICT = 1200

FLOOD_THRESHOLD = 0.0

OUTPUT_FOLDER = "data"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==========================================
# 3. GENERATE DATA
# ==========================================

total_flood_records = 0
total_no_flood_records = 0

for district, rivers in district_rivers.items():

    river_names = list(rivers.keys())
    thresholds = list(rivers.values())

    # --------------------------------------
    # Generate dynamic CSV headers
    # --------------------------------------

    headers = ["rainfall_mm"]

    for river in river_names:

        headers.append(
            f"river_level_{river.lower()}_river_m"
        )

    headers.append("flood")

    filename = os.path.join(
        OUTPUT_FOLDER,
        district.lower().replace(" ", "_") + ".csv"
    )

    flood_count = 0
    no_flood_count = 0

    # ======================================
    # CREATE DISTRICT CSV
    # ======================================

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(headers)

        for _ in range(RECORDS_PER_DISTRICT):

            # ----------------------------------
            # A. GENERATE CURRENT RAINFALL
            # ----------------------------------

            rainfall = round(
                random.triangular(2, 180, 35),
                2
            )

            # ----------------------------------
            # B. GENERATE CURRENT RIVER LEVELS
            # ----------------------------------

            river_levels = []

            for threshold in thresholds:

                # Normal river conditions

                base_level = random.uniform(
                    threshold * 0.25,
                    threshold * 0.85
                )

                # Occasionally generate elevated
                # river conditions

                if random.random() < 0.10:

                    base_level = random.uniform(
                        threshold * 0.85,
                        threshold * 1.15
                    )

                # Current rainfall influence

                rainfall_effect = rainfall * random.uniform(
                    0.003,
                    0.009
                )

                # Measurement variation

                noise = random.gauss(0, 0.35)

                level = max(
                    0.1,
                    round(
                        base_level
                        + rainfall_effect
                        + noise,
                        2
                    )
                )

                river_levels.append(level)

            # ----------------------------------
            # C. NORMALIZE RIVER LEVELS
            # ----------------------------------

            normalized_levels = [

                level / threshold

                for level, threshold in zip(
                    river_levels,
                    thresholds
                )
            ]

            # ----------------------------------
            # D. CALCULATE RIVER STATISTICS
            # ----------------------------------

            average_level = (
                sum(normalized_levels)
                / len(normalized_levels)
            )

            maximum_level = max(normalized_levels)

            # ----------------------------------
            # E. CALCULATE FLOOD RISK
            # ----------------------------------

            rainfall_factor = rainfall / 100

            interaction = (
                rainfall_factor * average_level
            )

            risk_score = (
                -5.0
                + 1.0 * rainfall_factor
                + 2.0 * average_level
                + 0.8 * maximum_level
                + 2.0 * interaction
            )

            # ----------------------------------
            # F. DETERMINISTIC FLOOD CLASSIFICATION
            # ----------------------------------

            flood = int(
                risk_score >= FLOOD_THRESHOLD
            )

            # ----------------------------------
            # G. UPDATE CLASS COUNTS
            # ----------------------------------

            if flood == 1:

                flood_count += 1

            else:

                no_flood_count += 1

            # ----------------------------------
            # H. WRITE CSV RECORD
            # ----------------------------------

            row = [
                rainfall,
                *river_levels,
                flood
            ]

            writer.writerow(row)

    # ======================================
    # DISTRICT SUMMARY
    # ======================================

    total_flood_records += flood_count

    total_no_flood_records += no_flood_count

    flood_percentage = (
        flood_count / RECORDS_PER_DISTRICT
    ) * 100

    print("\n----------------------------------")
    print("District:", district)
    print("Total records:", RECORDS_PER_DISTRICT)
    print("Number of rivers:", len(river_names))
    print("Flood records:", flood_count)
    print("No flood records:", no_flood_count)
    print("Flood percentage:", round(flood_percentage, 2), "%")
    print("Saved:", filename)


# ==========================================
# 4. DATASET QUALITY REPORT
# ==========================================

print("\n\n====================================")
print("       DATASET QUALITY REPORT")
print("====================================")

for district in district_rivers:

    filename = os.path.join(
        OUTPUT_FOLDER,
        district.lower().replace(" ", "_") + ".csv"
    )

    df = pd.read_csv(filename)

    print("\nDistrict:", district)

    print("Records:", len(df))

    print("Flood:", (df["flood"] == 1).sum())

    print("No Flood:", (df["flood"] == 0).sum())

    print(
        "Flood percentage:",
        round(df["flood"].mean() * 100, 2),
        "%"
    )

    print(
        "Missing values:",
        df.isnull().sum().sum()
    )

    print(
        "Duplicate records:",
        df.duplicated().sum()
    )


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

total_districts = len(district_rivers)

total_records = (
    total_districts * RECORDS_PER_DISTRICT
)

print("\n====================================")
print("       FINAL GENERATION SUMMARY")
print("====================================")

print("Total districts:", total_districts)

print("Total records:", total_records)

print("Total flood records:", total_flood_records)

print("Total no-flood records:", total_no_flood_records)

print(
    "Overall flood percentage:",
    round(
        total_flood_records / total_records * 100,
        2
    ),
    "%"
)

print("Output folder:", OUTPUT_FOLDER)

print("\nAll district datasets generated successfully!")
