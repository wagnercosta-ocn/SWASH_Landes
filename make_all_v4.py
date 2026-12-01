
import numpy as np
import pandas as pd
import os
import glob
from math import radians, sin, cos
from datetime import datetime

# ==========================================================
# USER INPUTS
# ==========================================================

csv_file = (
    "/scratch/work/langercostaw/swash_landes/"
    "transects_processed/transects_processed.csv"
)

aut_folder = (
    "/scratch/work/langercostaw/swash_landes/"
    "swash_cases/OUT"
)

output_root = (
    "/scratch/work/langercostaw/swash_landes/"
    "swash_cases/swash_runs_noassi/"
)

# Date filter
start_date = "202501250000"
end_date = "202501312359"

start_dt = datetime.strptime(start_date, "%Y%m%d%H%M")
end_dt = datetime.strptime(end_date, "%Y%m%d%H%M")

# Maximum distance between transect and spectral point
MAX_DIST = 50000  # meters

os.makedirs(output_root, exist_ok=True)

# Matching report
matching_csv = os.path.join(
    output_root,
    "spectral_matching_report.csv"
)


# ==========================================================
# HAVERSINE DISTANCE
# ==========================================================

def haversine(lat1, lon1, lat2, lon2):

    R = 6371000.0

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1))
        * cos(radians(lat2))
        * sin(dlon / 2) ** 2
    )

    return 2 * R * np.arcsin(np.sqrt(a))


# ==========================================================
# LOAD TRANSECTS
# ==========================================================

print("\nLoading transects...")

df = pd.read_csv(csv_file)

transects = {}

for tid, g in df.groupby("transect_id"):

    g = g.sort_values("extension")

    offshore = g.iloc[-1]

    x = g["extension"].values[::-1].copy()

    depths = g["smooth_depth"].values[::-1] * -1

    x -= x.min()

    transects[tid] = {

        "lat": float(offshore["lat"]),
        "lon": float(offshore["lon"]),

        "angle": float(g["orientation_deg"].iloc[0]),

        "depths": depths,
        "x": x
    }

print(f"Loaded {len(transects)} transects.")


# ==========================================================
# READ OUT FILE
# Each block corresponds to one spectral location
# at one particular timestamp.
# ==========================================================

def read_aut_file(file):

    blocks = []

    with open(file, "r") as f:
        lines = f.readlines()

    i = 0

    while i < len(lines):

        parts = lines[i].split()

        # ----------------------------------------------
        # Identify a spectral block header
        # Header:
        # lat lon date nf nd d0 f0
        # ----------------------------------------------

        is_header = False

        if len(parts) == 7:

            try:

                float(parts[0])
                float(parts[1])

                datetime.strptime(
                    parts[2], "%Y%m%d%H%M"
                )

                nf = int(float(parts[3]))
                nd = int(float(parts[4]))

                d0 = float(parts[5])
                f0 = float(parts[6])

                is_header = nf > 0 and nd > 0

            except (ValueError, TypeError):
                is_header = False

        if not is_header:

            i += 1
            continue

        # ----------------------------------------------
        # Read header
        # ----------------------------------------------

        lat = float(parts[0])
        lon = float(parts[1])
        date = parts[2]

        i += 1

        # ----------------------------------------------
        # Read directional-frequency spectrum
        # ----------------------------------------------

        data = []

        for direction in range(nd):

            row = []

            while len(row) < nf:

                if i >= len(lines):

                    raise ValueError(
                        f"Incomplete spectrum in {file}, "
                        f"date={date}, direction={direction}"
                    )

                values = lines[i].split()
                i += 1

                if not values:
                    continue

                row.extend([float(v) for v in values])

            data.append(row[:nf])

        blocks.append({

            "lat": lat,
            "lon": lon,
            "date": date,

            "nf": nf,
            "nd": nd,

            "f0": f0,
            "d0": d0,

            "spec": np.array(data),

            "source_file": os.path.basename(file)

        })

    return blocks


# ==========================================================
# SPECTRUM QUALITY CONTROL
# ==========================================================

def check_spectrum_quality(freqs, Sf):

    if len(freqs) < 2:

        return False, 0, 0, ["Insufficient frequencies"]

    dfreq = np.diff(freqs)

    dfreq = np.append(dfreq, dfreq[-1])

    m0 = np.sum(Sf * dfreq)

    Hs = 4 * np.sqrt(m0) if m0 > 0 else 0

    fp = freqs[np.argmax(Sf)] if np.max(Sf) > 0 else 0

    Tp = 1 / fp if fp > 0 else 0

    flags = []

    if Hs < 0.05 or Hs > 20:
        flags.append(f"Hs={Hs:.2f}")

    if Tp < 2 or Tp > 25:
        flags.append(f"Tp={Tp:.2f}")

    return len(flags) == 0, Hs, Tp, flags


# ==========================================================
# WRITE SPECTRUM FILE
# ==========================================================

def write_spectrum(folder, tid, block):

    nf = block["nf"]

    f0 = block["f0"]

    freqs = np.array([
        f0 * (1.1 ** i) for i in range(nf)
    ])

    spec = block["spec"]

    # Integrate/sum over directional bins
    Sf = np.sum(spec, axis=0)

    ok, Hs, Tp, flags = check_spectrum_quality(
        freqs, Sf
    )

    if not ok:

        print(
            f"WARNING BAD SPECTRUM → {tid} "
            f"{block['date']} {flags}"
        )

    else:

        print(
            f"OK SPECTRUM → {tid} "
            f"{block['date']} "
            f"Hs={Hs:.2f} m Tp={Tp:.1f} s"
        )

    fname = f"{tid}_{block['date']}.sp1d"

    path = os.path.join(folder, fname)

    with open(path, "w") as f:

        f.write("SPEC1D\n")

        for fr, s in zip(freqs, Sf):

            f.write(f"{fr:.5f} {s:.6e}\n")

    return fname


# ==========================================================
# WRITE SWS FILE
# ==========================================================

def write_sws(folder, tid, data, spec_file, block):

    x = data["x"]

    dx = abs(np.mean(np.diff(x)))

    mxc = len(x)

    xlen = mxc * dx

    alfa = 270 - data["angle"]

    date = block["date"]

    sws_filename = f"{tid}_{date}.sws"

    path = os.path.join(folder, sws_filename)

    with open(path, "w") as f:

        f.write(f"PROJ 'Landes' '{tid}'\n")

        f.write(
            "SET 0 90 0.00001 200 2 NAUTICAL\n\n"
        )

        f.write("MODE DYN ONED\n\n")

        f.write(
            f"CGRID REG 0 0 {alfa:.2f} "
            f"{xlen:.2f} 0 {mxc-1} 0\n"
        )

        f.write("VERT 1\n")

        f.write(
            f"INPGRID BOTTOM 0 0 {alfa:.2f} "
            f"{mxc-1} 0 {abs(dx):.3f} 0\n"
        )

        f.write(
            f"READINP BOTTOM 1 '{tid}.bot' 1 0 FREE\n\n"
        )

        f.write("INIT ZERO\n\n")

        f.write(
            f"BOU SIDE W CCW BTYPE WEAK CON "
            f"SPECFILE '{spec_file}'\n\n"
        )

        f.write("BOU SIDE E CCW BTYPE RADIATION\n\n")

        f.write("FRIC MANNING 0.019\n")

        f.write("TIMEI METH EXPL 0.2 0.5\n")

        f.write("BREAK\n")

        f.write("NONHYDROSTATIC\n")

        f.write("QUANT HS SETUP HRUN DUR 40 MIN\n")

        f.write(
            f"FRAME 'GRID' 0 0 {alfa:.2f} "
            f"{xlen:.2f} 0 {mxc-1} 0\n"
        )

        f.write(
            f"BLOCK 'GRID' NOHEAD "
            f"'output_{tid}_{date}.mat' "
            f"LAY 3 XP DEPTH BOTL WATLEV "
            f"HRUN BRKP SETUP HSIG HRMS\n"
        )

        f.write("TEST 1,0\n")

        f.write(
            "COMPUTE 000000.000 0.0001 SEC 7200\n"
        )

        f.write("STOP\n")

    return sws_filename


# ==========================================================
# WRITE SWASHINIT
# ==========================================================

def write_swashinit(folder, sws_filename):

    path = os.path.join(folder, "swashinit")

    with open(path, "w") as f:

        f.write(
            "    6                                   "
            "version of initialisation file\n"
        )

        f.write(
            "Meteo France                            "
            "name of institute\n"
        )

        f.write(
            "    3                                   "
            "command file ref. number\n"
        )

        f.write(f"{sws_filename}\n")

        f.write(
            "    4                                   "
            "print file ref. number\n"
        )

        f.write("PRINT                                   print file name\n")

        f.write(
            "    4                                   "
            "test file ref. number\n"
        )

        f.write("\n")

        f.write(
            "    6                                   "
            "screen ref. number\n"
        )

        f.write(
            "99999                                   "
            "highest file ref. number\n"
        )

        f.write("$                                       comment identifier\n")

        f.write("                                               TAB character\n")

        f.write("\\                                       dir sep char in input file\n")

        f.write("/                                       dir sep char replacing previous one\n")

        f.write(
            "    7                                   "
            "default time coding option\n"
        )

        f.write(
            "    1                                   "
            "grid partitioning option\n"
        )

        f.write(
            "    1                                   "
            "option to merge output files\n"
        )


# ==========================================================
# MAIN LOOP
# ==========================================================

# ----------------------------------------------------------
# STEP 1: READ ALL OUT FILES
# ----------------------------------------------------------

print("\n==========================================")
print("STEP 1: READING ALL SPECTRAL FILES")
print("==========================================")

aut_files = sorted(
    glob.glob(os.path.join(aut_folder, "OUT*"))
)

print(f"Found {len(aut_files)} OUT files.")

spectra_by_date = {}

for aut in aut_files:

    print(f"\nReading: {os.path.basename(aut)}")

    blocks = read_aut_file(aut)

    for block in blocks:

        dt = datetime.strptime(
            block["date"], "%Y%m%d%H%M"
        )

        if not (start_dt <= dt <= end_dt):
            continue

        date = block["date"]

        if date not in spectra_by_date:

            spectra_by_date[date] = []

        spectra_by_date[date].append(block)


print("\nSpectral database summary:")

for date in sorted(spectra_by_date):

    print(
        f"{date}: "
        f"{len(spectra_by_date[date])} spectral points"
    )


# ----------------------------------------------------------
# STEP 2: MATCH EACH TRANSECT WITH ITS CLOSEST SPECTRUM
# ----------------------------------------------------------

print("\n==========================================")
print("STEP 2: MATCHING TRANSECTS AND SPECTRA")
print("==========================================")

matching_records = []

total_cases = 0

for tid, data in transects.items():

    print(f"\nProcessing transect: {tid}")

    for date in sorted(spectra_by_date):

        blocks = spectra_by_date[date]

        if len(blocks) == 0:
            continue

        # ----------------------------------------------
        # Calculate distances to ALL spectral points
        # available at this timestamp
        # ----------------------------------------------

        distances = np.array([

            haversine(
                data["lat"],
                data["lon"],
                block["lat"],
                block["lon"]
            )

            for block in blocks

        ])

        # ----------------------------------------------
        # Select nearest spectral point
        # ----------------------------------------------

        closest_idx = int(np.argmin(distances))

        min_dist = float(distances[closest_idx])

        block = blocks[closest_idx]

        # ----------------------------------------------
        # Save matching information
        # ----------------------------------------------

        record = {

            "transect_id": tid,

            "date": date,

            "transect_lat": data["lat"],
            "transect_lon": data["lon"],

            "spectrum_lat": block["lat"],
            "spectrum_lon": block["lon"],

            "distance_m": min_dist,

            "source_file": block["source_file"],

            "status": None

        }

        # ----------------------------------------------
        # Check maximum distance
        # ----------------------------------------------

        if min_dist > MAX_DIST:

            record["status"] = "SKIPPED_TOO_FAR"

            matching_records.append(record)

            print(
                f"SKIP → {tid} {date} | "
                f"Nearest point: {min_dist/1000:.2f} km"
            )

            continue

        record["status"] = "MATCHED"

        matching_records.append(record)

        print(
            f"MATCH → {tid} {date} | "
            f"Distance: {min_dist/1000:.2f} km | "
            f"Source: {block['source_file']} | "
            f"Spectral coordinates: "
            f"{block['lat']:.4f}, {block['lon']:.4f}"
        )

        # ----------------------------------------------
        # CREATE CASE FOLDER
        # ----------------------------------------------

        transect_folder = os.path.join(
            output_root,
            str(tid)
        )

        case_folder = os.path.join(
            transect_folder,
            f"case_{date}"
        )

        os.makedirs(case_folder, exist_ok=True)

        # ----------------------------------------------
        # WRITE BOT FILE
        # ----------------------------------------------

        bot_path = os.path.join(
            case_folder,
            f"{tid}.bot"
        )

        np.savetxt(
            bot_path,
            data["depths"],
            fmt="%.5f"
        )

        # ----------------------------------------------
        # WRITE SPECTRUM FILE
        # Uses ONLY the selected nearest block
        # ----------------------------------------------

        spec_file = write_spectrum(
            case_folder,
            tid,
            block
        )

        # ----------------------------------------------
        # WRITE SWS FILE
        # ----------------------------------------------

        sws_filename = write_sws(
            case_folder,
            tid,
            data,
            spec_file,
            block
        )

        # ----------------------------------------------
        # WRITE SWASHINIT
        # ----------------------------------------------

        write_swashinit(
            case_folder,
            sws_filename
        )

        total_cases += 1


# ----------------------------------------------------------
# STEP 3: SAVE MATCHING REPORT
# ----------------------------------------------------------

print("\n==========================================")
print("STEP 3: SAVING MATCHING REPORT")
print("==========================================")

matching_df = pd.DataFrame(matching_records)

matching_df.to_csv(
    matching_csv,
    index=False
)

print(f"\nMatching report saved: {matching_csv}")

if not matching_df.empty:

    print("\nMatching statistics:")

    print(
        matching_df["status"].value_counts()
    )

    matched_df = matching_df[
        matching_df["status"] == "MATCHED"
    ]

    if not matched_df.empty:

        print(
            "\nMean matching distance: "
            f"{matched_df['distance_m'].mean()/1000:.2f} km"
        )

        print(
            "Maximum matching distance: "
            f"{matched_df['distance_m'].max()/1000:.2f} km"
        )


print("\n==========================================")
print("PIPELINE COMPLETED")
print("==========================================")

print(f"Total SWASH cases generated: {total_cases}")

print(f"Matching report: {matching_csv}")
