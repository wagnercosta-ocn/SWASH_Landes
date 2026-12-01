
import os
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat

'''
This code processes SWASH results per transect and saves:

1. Individual profile CSV files containing:
   - position
   - bottom elevation
   - water level (assimilation)
   - water level (no assimilation)
   - setup (assimilation)
   - setup (no assimilation)

2. One aggregated CSV containing runup results for all
   transects and dates.

Runup criterion:
|Watlev - bottom elevation| < 0.01 m

The first point satisfying this condition along the
profile is considered the wave runup location.
'''

# ============================================================
# DIRECTORIES
# ============================================================

# Text file containing the list of case folders
txt_file = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs/case_list.txt'
)

# Simulation WITH assimilation
root_dir_assim = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs'
)

# Simulation WITHOUT assimilation
root_dir_noassim = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs_noassi'
)

# Output directory
results_dir = os.path.join(
    '/scratch/work/langercostaw/swash_landes/swash_cases',
    'results_per_transect'
)

os.makedirs(results_dir, exist_ok=True)

# ============================================================
# SETTINGS
# ============================================================

mat_pattern = '*.mat'

# Runup tolerance (1 cm)
RUNUP_TOLERANCE = 0.01


# ============================================================
# FUNCTION: FIND MATLAB VARIABLE
# ============================================================

def find_variable(data, name):

    for key in data.keys():
        if name in key:
            return key

    return None


# ============================================================
# FUNCTION: CALCULATE WAVE RUNUP
# ============================================================

def calculate_runup(xp, botlev, watlev, tolerance=0.01):

    '''
    Find the first point along the profile where the water
    level and bottom elevation differ by less than tolerance.

    Parameters
    ----------
    xp : array
        Horizontal position along the transect.

    botlev : array
        Bottom elevation (m).

    watlev : array
        Water level (m).

    tolerance : float
        Maximum difference between water level and bottom (m).

    Returns
    -------
    x_runup : float
        Horizontal runup position.

    z_runup : float
        Water level elevation at runup.
    '''

    xp = np.asarray(xp).flatten()
    botlev = np.asarray(botlev).flatten()
    watlev = np.asarray(watlev).flatten()

    if not (len(xp) == len(botlev) == len(watlev)):
        raise ValueError(
            "xp, botlev and watlev must have the same length"
        )

    # Difference between water level and bottom elevation
    dz = np.abs(watlev - botlev)

    # Identify valid points satisfying the runup criterion
    valid = (
        np.isfinite(xp) &
        np.isfinite(botlev) &
        np.isfinite(watlev) &
        (dz < tolerance)
    )

    indices = np.where(valid)[0]

    # No valid runup point found
    if len(indices) == 0:
        return np.nan, np.nan

    # First point satisfying the criterion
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
# INITIALIZE RUNUP RESULTS LIST
# ============================================================

all_runup_results = []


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
        continue

    if len(mat_files_noassim) == 0:
        print('  No non-assimilation .mat file found.')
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
                    f'{name} is not a 1D array: shape={arr.shape}'
                )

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

    except Exception as e:

        print(f'  Error processing {rel_folder}: {e}')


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

print('\n========================================')
print('PROCESSING COMPLETED')
print('========================================')

print(f'Total runup records: {len(df_all_runup)}')

print(f'Runup CSV saved to: {output_runup_csv}')

print('\nRunup results:')
print(df_all_runup)
