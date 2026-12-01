
import os
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat

'''
This code gets SWASH results per transect and saves:
1. Water level and bottom profile in CSV files.
2. Wave runup (x and z) in separate CSV files.

Runup criterion:
|Watlev - bottom elevation| < 0.01 m

The first point satisfying the criterion along the profile
is considered the wave runup location.
'''

# ============================================================
# DIRECTORIES
# ============================================================

txt_file = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs/case_list.txt'
)

root_dir_assim = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs'
)

root_dir_noassim = (
    '/scratch/work/langercostaw/swash_landes/'
    'swash_cases/swash_runs_noassi'
)

results_dir = os.path.join(
    '/scratch/work/langercostaw/swash_landes/swash_cases',
    'results_per_transect'
)

os.makedirs(results_dir, exist_ok=True)

# Separate directory for runup results
runup_dir = os.path.join(results_dir, 'runup')

os.makedirs(runup_dir, exist_ok=True)

# ============================================================
# SETTINGS
# ============================================================

mat_pattern = '*.mat'
RUNUP_TOLERANCE = 0.01  # 1 cm

# ============================================================
# FUNCTION TO CALCULATE RUNUP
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

    # Check that arrays have the same size
    if not (len(xp) == len(botlev) == len(watlev)):
        raise ValueError("xp, botlev and watlev must have the same length")

    # Difference between water level and bottom
    dz = np.abs(watlev - botlev)

    # Valid points
    valid = (
        np.isfinite(xp) &
        np.isfinite(botlev) &
        np.isfinite(watlev) &
        (dz < tolerance)
    )

    indices = np.where(valid)[0]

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
# MAIN LOOP
# ============================================================

for rel_folder in relative_folders:

    folder_assim = os.path.join(root_dir_assim, rel_folder)
    folder_noassim = os.path.join(root_dir_noassim, rel_folder)

    print(f'\nProcessing case: {rel_folder}')

    # --------------------------------------------------------
    # SEARCH FOR MATLAB FILES
    # --------------------------------------------------------

    mat_files_assim = sorted(
        glob.glob(os.path.join(folder_assim, mat_pattern))
    )

    mat_files_noassim = sorted(
        glob.glob(os.path.join(folder_noassim, mat_pattern))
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
        # FIND VARIABLES
        # ====================================================

        def find_variable(data, name):

            for key in data.keys():
                if name in key:
                    return key

            return None

        watlev_key_assim = find_variable(data_assim, 'Watlev')
        watlev_key_noassim = find_variable(data_noassim, 'Watlev')

        setup_key_assim = find_variable(data_assim, 'Setup')
        setup_key_noassim = find_variable(data_noassim, 'Setup')

        if any(v is None for v in [
            watlev_key_assim, watlev_key_noassim,
            setup_key_assim, setup_key_noassim
        ]):
            print('  Required variable not found.')
            continue

        # ====================================================
        # READ VARIABLES
        # ====================================================

        xp = np.asarray(data_assim['Xp']).squeeze()

        # Bottom elevation (positive upward)
        botlev = -np.asarray(data_assim['Botlev']).squeeze()

        watlev_assim = np.asarray(
            data_assim[watlev_key_assim]
        ).squeeze()

        watlev_noassim = np.asarray(
            data_noassim[watlev_key_noassim]
        ).squeeze()

        setup_assim = np.asarray(
            data_assim[setup_key_assim]
        ).squeeze()

        setup_noassim = np.asarray(
            data_noassim[setup_key_noassim]
        ).squeeze()

        # ====================================================
        # PROFILE DATAFRAME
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
        # OUTPUT NAMES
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

        df.to_csv(output_path, index=False)

        print(f'  Profile saved: {output_path}')

        # ====================================================
        # CALCULATE WAVE RUNUP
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
        # RUNUP DATAFRAME
        # ====================================================

        df_runup = pd.DataFrame({

            'simulation': [
                'assimilation',
                'no_assimilation'
            ],

            'x_runup': [
                x_runup_assim,
                x_runup_noassim
            ],

            'z_runup': [
                z_runup_assim,
                z_runup_noassim
            ]

        })

        # ====================================================
        # SAVE RUNUP DATA IN A SEPARATE CSV
        # ====================================================

        runup_output_path = os.path.join(
            runup_dir,
            output_name.replace('.csv', '_runup.csv')
        )

        df_runup.to_csv(runup_output_path, index=False)

        print(f'  Runup saved: {runup_output_path}')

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

    except Exception as e:

        print(f'  Error: {e}')
