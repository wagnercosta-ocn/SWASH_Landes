
import os
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat

# ============================================================
# DIRECTORIES
# ============================================================

txt_file = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs/case_list.txt'
)

root_dir_assim = (
    '/scratch/work/langercostaw/swash_outputs_assi'
)

root_dir_noassim = (
    '/scratch/work/langercostaw/swash_outputs_noassi'
)

results_dir = (
    '/scratch/work/langercostaw/results_SWASH_per_transect_Herminia'
)

os.makedirs(results_dir, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

mat_pattern = '*.mat'

# Runup tolerance (1 cm)
RUNUP_TOLERANCE = 0.01

# Minimum percentage of valid water-level values required
# BOTH assimilation and no-assimilation must satisfy this.
MIN_VALID_WATLEV_FRACTION = 0.50


# ============================================================
# FUNCTION: FIND MATLAB VARIABLE
# ============================================================

def find_variable(data, name):

    for key in data.keys():

        if name in key:
            return key

    return None


# ============================================================
# FUNCTION: CHECK WATER LEVEL QUALITY
# ============================================================

def check_waterlevel_quality(
    watlev,
    min_valid_fraction=0.50
):

    watlev = np.asarray(watlev).flatten()

    total = len(watlev)

    if total == 0:

        return False, 0.0, 0, 0

    # Count valid finite values
    valid = np.isfinite(watlev)

    n_valid = np.sum(valid)

    n_nan = total - n_valid

    valid_fraction = n_valid / total

    # Accept only if the required percentage is satisfied
    ok = valid_fraction > min_valid_fraction

    return ok, valid_fraction, n_valid, n_nan


# ============================================================
# FUNCTION: CALCULATE WAVE RUNUP
# ============================================================

def calculate_runup(
    xp,
    botlev,
    watlev,
    tolerance=0.01
):

    xp = np.asarray(xp).flatten()

    botlev = np.asarray(botlev).flatten()

    watlev = np.asarray(watlev).flatten()

    if not (
        len(xp) == len(botlev) == len(watlev)
    ):

        raise ValueError(
            "xp, botlev and watlev must have the same length"
        )

    # Difference between water level and bottom elevation
    dz = np.abs(watlev - botlev)

    # Valid points satisfying runup criterion
    valid = (
        np.isfinite(xp) &
        np.isfinite(botlev) &
        np.isfinite(watlev) &
        (dz < tolerance)
    )

    indices = np.where(valid)[0]

    if len(indices) == 0:

        return np.nan, np.nan

    # First valid runup point
    idx = indices[0]

    x_runup = xp[idx]

    z_runup = watlev[idx]

    return x_runup, z_runup


# ============================================================
# READ LIST OF CASE FOLDERS
# ============================================================

with open(txt_file, 'r') as f:

    relative_folders = [
        line.strip()
        for line in f
        if line.strip()
    ]


# ============================================================
# INITIALIZE RESULTS
# ============================================================

all_runup_results = []

# Quality control statistics
n_processed = 0
n_skipped_nan = 0
n_skipped_missing = 0
n_errors = 0


# ============================================================
# MAIN LOOP
# ============================================================

for rel_folder in relative_folders:

    # --------------------------------------------------------
    # BUILD PATHS
    # --------------------------------------------------------

    folder_assim = os.path.join(
        root_dir_assim,
        rel_folder
    )

    folder_noassim = os.path.join(
        root_dir_noassim,
        rel_folder
    )

    print(f'\nProcessing case: {rel_folder}')

    # --------------------------------------------------------
    # SEARCH FOR MATLAB FILES
    # --------------------------------------------------------

    mat_files_assim = sorted(
        glob.glob(
            os.path.join(folder_assim, mat_pattern)
        )
    )

    mat_files_noassim = sorted(
        glob.glob(
            os.path.join(folder_noassim, mat_pattern)
        )
    )

    if len(mat_files_assim) == 0:

        print('  No assimilation .mat file found.')

        n_skipped_missing += 1

        continue

    if len(mat_files_noassim) == 0:

        print('  No non-assimilation .mat file found.')

        n_skipped_missing += 1

        continue

    mat_file_assim = mat_files_assim[0]

    mat_file_noassim = mat_files_noassim[0]

    try:

        # ====================================================
        # LOAD MATLAB FILES
        # ====================================================

        data_assim = loadmat(mat_file_assim)

        data_noassim = loadmat(mat_file_noassim)

        # ====================================================
        # FIND REQUIRED VARIABLES
        # ====================================================

        watlev_key_assim = find_variable(
            data_assim, 'Watlev'
        )

        watlev_key_noassim = find_variable(
            data_noassim, 'Watlev'
        )

        setup_key_assim = find_variable(
            data_assim, 'Setup'
        )

        setup_key_noassim = find_variable(
            data_noassim, 'Setup'
        )

        if any(v is None for v in [
            watlev_key_assim,
            watlev_key_noassim,
            setup_key_assim,
            setup_key_noassim
        ]):

            print('  Required variable not found.')

            n_skipped_missing += 1

            continue

        # ====================================================
        # READ VARIABLES
        # ====================================================

        # Transect position
        xp = np.asarray(
            data_assim['Xp']
        ).squeeze()

        # Bottom elevation (positive upward)
        botlev = -np.asarray(
            data_assim['Botlev']
        ).squeeze()

        # Water levels
        watlev_assim = np.asarray(
            data_assim[watlev_key_assim]
        ).squeeze()

        watlev_noassim = np.asarray(
            data_noassim[watlev_key_noassim]
        ).squeeze()

        # Wave setup
        setup_assim = np.asarray(
            data_assim[setup_key_assim]
        ).squeeze()

        setup_noassim = np.asarray(
            data_noassim[setup_key_noassim]
        ).squeeze()

        # ====================================================
        # CHECK ARRAY DIMENSIONS
        # ====================================================

        arrays = {

            'xp': xp,
            'botlev': botlev,

            'watlev_assim': watlev_assim,
            'watlev_noassim': watlev_noassim,

            'setup_assim': setup_assim,
            'setup_noassim': setup_noassim

        }

        for name, arr in arrays.items():

            if arr.ndim != 1:

                raise ValueError(
                    f'{name} is not a 1D array: '
                    f'shape={arr.shape}'
                )

        # ====================================================
        # CHECK ARRAY LENGTHS
        # ====================================================

        expected_length = len(xp)

        for name, arr in arrays.items():

            if len(arr) != expected_length:

                raise ValueError(
                    f'{name} has {len(arr)} values, '
                    f'expected {expected_length}'
                )

        # ====================================================
        # WATER LEVEL QUALITY CONTROL
        # ====================================================

        (
            ok_assim,
            valid_fraction_assim,
            n_valid_assim,
            n_nan_assim
        ) = check_waterlevel_quality(
            watlev_assim,
            MIN_VALID_WATLEV_FRACTION
        )

        (
            ok_noassim,
            valid_fraction_noassim,
            n_valid_noassim,
            n_nan_noassim
        ) = check_waterlevel_quality(
            watlev_noassim,
            MIN_VALID_WATLEV_FRACTION
        )

        print(
            f'  Water level quality:'
        )

        print(
            f'    Assimilation: '
            f'{100*valid_fraction_assim:.1f}% valid '
            f'({n_valid_assim}/{len(watlev_assim)})'
        )

        print(
            f'    No assimilation: '
            f'{100*valid_fraction_noassim:.1f}% valid '
            f'({n_valid_noassim}/{len(watlev_noassim)})'
        )

        # ----------------------------------------------------
        # DISCARD CASE IF EITHER SIMULATION HAS TOO MANY NaNs
        # ----------------------------------------------------

        if not (ok_assim and ok_noassim):

            print(
                '  SKIPPED: Too many NaN/invalid '
                'water-level values.'
            )

            n_skipped_nan += 1

            continue

        print('  Water level quality: PASSED')

        # ====================================================
        # CREATE PROFILE DATAFRAME
        # ====================================================

        df = pd.DataFrame({

            'position': xp,

            'depth': botlev,

            'watlev_assim': watlev_assim,

            'watlev_noassim': watlev_noassim,

            'setup_assim': setup_assim,

            'setup_noassim': setup_noassim

        })

        # ====================================================
        # IDENTIFY DATE AND TRANSECT
        # ====================================================

        folder_parts = rel_folder.split(os.sep)

        transect_id = folder_parts[0]

        case_date = folder_parts[1]

        output_name = f'{case_date}_{transect_id}.csv'

        # ====================================================
        # CALCULATE RUNUP
        # ====================================================

        # Assimilation
        x_runup_assim, z_runup_assim = calculate_runup(
            xp,
            botlev,
            watlev_assim,
            RUNUP_TOLERANCE
        )

        # No assimilation
        x_runup_noassim, z_runup_noassim = calculate_runup(
            xp,
            botlev,
            watlev_noassim,
            RUNUP_TOLERANCE
        )

        # ====================================================
        # CALCULATE RUNUP DIFFERENCE
        # ====================================================

        difference = (
            z_runup_assim - z_runup_noassim
        )

        # ====================================================
        # SAVE PROFILE DATA
        # ====================================================

        output_path = os.path.join(
            results_dir,
            output_name
        )

        df.to_csv(
            output_path,
            index=False
        )

        print(f'  Profile saved: {output_path}')

        # ====================================================
        # COLLECT RESULTS
        # ====================================================

        all_runup_results.append({

            'date': case_date,

            'transect_id': transect_id,

            'runup_noassim': z_runup_noassim,

            'runup_assim': z_runup_assim,

            'difference': difference

        })

        # ====================================================
        # PRINT RESULTS
        # ====================================================

        print(
            f'  Assimilation: '
            f'x = {x_runup_assim:.3f}, '
            f'z = {z_runup_assim:.3f}'
        )

        print(
            f'  No assimilation: '
            f'x = {x_runup_noassim:.3f}, '
            f'z = {z_runup_noassim:.3f}'
        )

        print(
            f'  Runup difference = {difference:.3f} m'
        )

        n_processed += 1

    except Exception as e:

        print(
            f'  Error processing {rel_folder}: {e}'
        )

        n_errors += 1


# ============================================================
# SAVE ALL RUNUP RESULTS IN ONE CSV
# ============================================================

df_all_runup = pd.DataFrame(
    all_runup_results,
    columns=[
        'date',
        'transect_id',
        'runup_noassim',
        'runup_assim',
        'difference'
    ]
)

# Sort by date and transect
if not df_all_runup.empty:

    df_all_runup = df_all_runup.sort_values(
        by=['date', 'transect_id']
    )

# Output CSV
output_runup_csv = os.path.join(
    results_dir,
    'all_transects_runup.csv'
)

df_all_runup.to_csv(
    output_runup_csv,
    index=False
)


# ============================================================
# FINAL STATISTICS
# ============================================================

print('\n========================================')
print('PROCESSING COMPLETED')
print('========================================')

print(f'Total cases in list: {len(relative_folders)}')

print(f'Successfully processed: {n_processed}')

print(f'Skipped (too many NaNs): {n_skipped_nan}')

print(f'Skipped (missing files/variables): {n_skipped_missing}')

print(f'Errors: {n_errors}')

print(f'Total runup records: {len(df_all_runup)}')

print(f'Runup CSV saved to: {output_runup_csv}')

print('\nRunup results:')

print(df_all_runup)
