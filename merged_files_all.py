
import os
import re
import glob
import numpy as np

from scipy.io import loadmat, savemat


# ==========================================================
# USER SETTINGS
# ==========================================================

# File containing the list of case directories
CASES_LIST = "cases_list.txt"

# Coordinate variable
COORD_VAR = "Xp"

# Numerical tolerances
X_TOL = 1e-5
VALUE_RTOL = 1e-5
VALUE_ATOL = 1e-6

# Values considered missing.
# Zero is deliberately NOT included.
MISSING_VALUES = [-999.0, -9999.0, 1e20, 1e30]

# Keep original processor files
DELETE_PROCESSOR_FILES = False

# Do not overwrite existing merged files
OVERWRITE = False

# Compress output MATLAB files
COMPRESS = True


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def is_missing(values):

    mask = ~np.isfinite(values)

    for missing_value in MISSING_VALUES:
        mask |= np.isclose(
            values,
            missing_value,
            rtol=0,
            atol=1e-12
        )

    return mask


def load_case_list(filename):

    if not os.path.isfile(filename):
        raise FileNotFoundError(
            f"Case list not found: {filename}"
        )

    script_dir = os.path.dirname(os.path.abspath(__file__))

    cases = []

    with open(filename, "r") as f:

        for line in f:

            line = line.strip()

            # Ignore empty lines and comments
            if not line or line.startswith("#"):
                continue

            # Expand environment variables and ~
            line = os.path.expandvars(
                os.path.expanduser(line)
            )

            # Resolve relative paths relative to script directory
            if not os.path.isabs(line):
                line = os.path.join(script_dir, line)

            cases.append(os.path.abspath(line))

    return cases


def find_processor_files(case_dir):

    files = glob.glob(
        os.path.join(case_dir, "*.mat-[0-9][0-9][0-9]")
    )

    files = sorted(files)

    # Group files by their common base filename
    groups = {}

    for filename in files:

        basename = os.path.basename(filename)

        match = re.match(
            r"^(.*\.mat)-(\d{3})$",
            basename
        )

        if match is None:
            continue

        base_name = match.group(1)

        groups.setdefault(base_name, []).append(filename)

    return groups


def build_global_grid(coordinate_arrays):

    all_coordinates = np.concatenate(
        [np.asarray(x).ravel() for x in coordinate_arrays]
    )

    all_coordinates = all_coordinates[
        np.isfinite(all_coordinates)
    ]

    if len(all_coordinates) == 0:
        raise ValueError("No valid coordinates found.")

    all_coordinates = np.sort(all_coordinates)

    unique_coordinates = []

    for x in all_coordinates:

        if (
            not unique_coordinates
            or abs(x - unique_coordinates[-1]) > X_TOL
        ):
            unique_coordinates.append(float(x))

    return np.asarray(unique_coordinates)


def map_coordinates(local_x, global_x):

    indices = np.searchsorted(global_x, local_x)

    indices = np.clip(
        indices,
        0,
        len(global_x) - 1
    )

    # Check nearest neighbour on the left
    left = np.maximum(indices - 1, 0)

    use_left = (
        np.abs(global_x[left] - local_x)
        <
        np.abs(global_x[indices] - local_x)
    )

    indices[use_left] = left[use_left]

    errors = np.abs(global_x[indices] - local_x)

    if np.any(errors > X_TOL):

        raise ValueError(
            "Could not map some processor coordinates "
            "onto the global coordinate grid."
        )

    return indices


# ==========================================================
# MERGE ONE MATLAB OUTPUT GROUP
# ==========================================================

def merge_matlab_group(processor_files, output_file):

    print(f"\nMerging: {os.path.basename(output_file)}")
    print(f"Number of processor files: {len(processor_files)}")

    if os.path.exists(output_file) and not OVERWRITE:

        print("  SKIPPED: merged file already exists.")
        return False

    # ------------------------------------------------------
    # Load processor files
    # ------------------------------------------------------

    data_list = []

    for filename in processor_files:

        data = loadmat(filename)

        if COORD_VAR not in data:
            raise KeyError(
                f"{COORD_VAR} not found in {filename}"
            )

        local_x = np.asarray(
            data[COORD_VAR]
        ).ravel()

        data_list.append({
            "filename": filename,
            "data": data,
            "x": local_x
        })

    # ------------------------------------------------------
    # Build global coordinate grid
    # ------------------------------------------------------

    global_x = build_global_grid(
        [item["x"] for item in data_list]
    )

    n_global = len(global_x)

    # Preserve the orientation of the first processor file
    descending = (
        data_list[0]["x"][0] >
        data_list[0]["x"][-1]
    )

    if descending:
        mapping_grid = global_x[::-1]
    else:
        mapping_grid = global_x

    print(f"  Global points: {n_global}")

    # ------------------------------------------------------
    # Identify variables
    # ------------------------------------------------------

    variable_names = set()

    for item in data_list:

        variable_names.update(
            key for key in item["data"]
            if not key.startswith("__")
        )

    output_data = {}

    # ------------------------------------------------------
    # Merge each variable
    # ------------------------------------------------------

    for variable in sorted(variable_names):

        if variable == COORD_VAR:
            merged = mapping_grid.copy()

            if descending:
                merged = merged[::-1]

            output_data[variable] = merged.reshape(1, -1)

            continue

        # Check whether this variable is spatial
        spatial = True

        for item in data_list:

            if variable not in item["data"]:
                spatial = False
                break

            values = np.asarray(
                item["data"][variable]
            ).ravel()

            if len(values) != len(item["x"]):
                spatial = False
                break

        # --------------------------------------------------
        # Spatial variable
        # --------------------------------------------------

        if spatial:

            merged = np.full(
                n_global,
                np.nan,
                dtype=float
            )

            for item in data_list:

                local_x = item["x"]

                values = np.asarray(
                    item["data"][variable]
                ).ravel().astype(float)

                indices = map_coordinates(
                    local_x,
                    mapping_grid
                )

                valid = ~is_missing(values)

                for idx, value, is_valid in zip(
                    indices,
                    values,
                    valid
                ):

                    if not is_valid:
                        continue

                    previous = merged[idx]

                    if np.isnan(previous):

                        merged[idx] = value

                    elif not np.isclose(
                        previous,
                        value,
                        rtol=VALUE_RTOL,
                        atol=VALUE_ATOL
                    ):

                        raise ValueError(
                            f"Conflicting values in variable "
                            f"'{variable}' at Xp={mapping_grid[idx]:.6f}. "
                            f"Existing={previous}, new={value}. "
                            f"File={item['filename']}"
                        )

            if descending:
                merged = merged[::-1]

            output_data[variable] = merged.reshape(1, -1)

            print(
                f"  Spatial: {variable:<30} "
                f"valid={np.count_nonzero(np.isfinite(merged))}"
            )

        # --------------------------------------------------
        # Non-spatial variable
        # --------------------------------------------------

        else:

            reference = None

            for item in data_list:

                if variable not in item["data"]:
                    continue

                current = np.asarray(
                    item["data"][variable]
                )

                if reference is None:

                    reference = current

                elif not np.array_equal(
                    reference,
                    current,
                    equal_nan=True
                ):

                    raise ValueError(
                        f"Non-spatial variable '{variable}' "
                        "differs between processor files."
                    )

            if reference is not None:

                output_data[variable] = reference

                print(
                    f"  Non-spatial: {variable}"
                )

    # ------------------------------------------------------
    # Save merged MATLAB file
    # ------------------------------------------------------

    savemat(
        output_file,
        output_data,
        do_compression=COMPRESS
    )

    print(f"  SAVED: {output_file}")

    # ------------------------------------------------------
    # Optionally delete processor files
    # ------------------------------------------------------

    if DELETE_PROCESSOR_FILES:

        for filename in processor_files:
            os.remove(filename)

        print("  Original processor files deleted.")

    return True


# ==========================================================
# PROCESS ONE CASE DIRECTORY
# ==========================================================

def process_case(case_dir):

    print("\n" + "=" * 70)
    print(f"CASE: {case_dir}")
    print("=" * 70)

    if not os.path.isdir(case_dir):

        print("ERROR: Case directory does not exist.")
        return 0, 1

    groups = find_processor_files(case_dir)

    if not groups:

        print("No processor MATLAB files found.")
        return 0, 0

    print(f"Found {len(groups)} MATLAB output group(s).")

    merged_count = 0
    error_count = 0

    for base_name, processor_files in sorted(groups.items()):

        output_file = os.path.join(
            case_dir,
            base_name
        )

        try:

            success = merge_matlab_group(
                processor_files,
                output_file
            )

            if success:
                merged_count += 1

        except Exception as error:

            error_count += 1

            print("\n  ERROR while merging:")
            print(f"  {base_name}")
            print(f"  {type(error).__name__}: {error}")

            print("  Processor files were preserved.")

    return merged_count, error_count


# ==========================================================
# MAIN
# ==========================================================

def main():

    cases = load_case_list(CASES_LIST)

    print("=" * 70)
    print("SWASH MATLAB OUTPUT BATCH MERGER")
    print("=" * 70)

    print(f"Cases listed: {len(cases)}")

    total_merged = 0
    total_errors = 0

    for case_number, case_dir in enumerate(cases, start=1):

        print(
            f"\n\nPROCESSING CASE "
            f"{case_number}/{len(cases)}"
        )

        merged, errors = process_case(case_dir)

        total_merged += merged
        total_errors += errors

    # ------------------------------------------------------
    # Final summary
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("BATCH PROCESSING FINISHED")
    print("=" * 70)

    print(f"Cases processed: {len(cases)}")
    print(f"MATLAB groups merged: {total_merged}")
    print(f"Errors: {total_errors}")

    print("=" * 70)


if __name__ == "__main__":
    main()
