from phd_filter_RF import *
import f_util_RF as f_util_rf
from passiveRadarClass_radar import droneGrTruth
from scipy import constants
import random
from scipy.io import savemat
from numpy import genfromtxt
import signal
import sys
import os
import numpy as np
import math
import json
from pathlib import Path
import re

# Set environment variable to prevent numpy/scipy Fortran issues
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'

# -------------------------------------------------------------------------------------------------------
# Docker Detection and Environment Variable Loading
# -------------------------------------------------------------------------------------------------------

def is_running_in_docker():
    """
    Detects if the code is running inside a Docker container.
    Returns True if running in Docker, False otherwise.
    """
    return os.path.exists('/.dockerenv')

def load_environment_variables():
    """
    Load environment variables based on execution environment.
    - If in Docker: uses environment variables from container
    - If not in Docker: loads from .env file and overrides paths for local execution
    """
    if is_running_in_docker():
        print("Running inside Docker container - using container environment variables")
        # Environment variables are already loaded from the container
    else:
        print("Running outside Docker - loading .env file")
        try:
            from dotenv import load_dotenv
            from pathlib import Path
            
            env_path = Path(__file__).parent.parent / '.env'
            
            load_dotenv(env_path, override=True)
            print(f"Loaded environment variables from: {env_path}")
            
            # Override Docker-specific paths to local paths when running outside Docker
            os.environ['OUTPUT_DATA_FILE'] = '..'+os.environ['OUTPUT_DATA_FILE']
            print("Overriding OUTPUT_DATA_FILE to: "+os.environ['OUTPUT_DATA_FILE'])
        
        
            os.environ['OUTPUT_DOA_FILE'] = '..'+os.environ['OUTPUT_DOA_FILE']
            print("Overriding OUTPUT_DOA_FILE to: "+os.environ['OUTPUT_DOA_FILE'])
                
        except ImportError:
            print("Warning: python-dotenv not installed. Install with: pip install python-dotenv")
            print("Environment variables from .env file will not be loaded.")
        except Exception as e:
            print(f"Warning: Could not load .env file: {e}")

# Load environment variables on module import
load_environment_variables()

# Import httpRequests AFTER environment variables are loaded so it can use them
from httpRequests import postSaveDroneLocation

# Helper function to get output directory for saving files
def get_output_dir():
    """Returns the output directory path. Uses OUTPUT_DIR env var if set, otherwise current directory."""
    output_dir = os.environ.get('OUTPUT_DIR', '.')
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def get_output_path(filename):
    """Returns the full path for an output file, using the output directory."""
    return os.path.join(get_output_dir(), filename)

# Load PHD filter parameters from environment or use defaults
def get_phd_param(key: str, default_value, param_type=float):
    """Load PHD parameter from environment variable with type conversion."""
    env_key = f'PHD_{key.upper()}'
    if env_key in os.environ:
        try:
            return param_type(os.environ[env_key])
        except (ValueError, TypeError) as e:
            print(f"[WARNING] Invalid value for {env_key}: {e}. Using default: {default_value}")
            return default_value
    return default_value

_phd_params = {
    'J_max': get_phd_param('j_max', 400000, int),
    'J_target': get_phd_param('j_target', 400000, int),
    'sigma_v': get_phd_param('sigma_v', 3.0, float),
    'std_range': get_phd_param('std_range', 6, int), # 6 the old data
    'std_doppler': get_phd_param('std_doppler', 4, int), # 4 the old data
    'std_range_rf': get_phd_param('std_range_rf', 3.0, float), # 3.0 the old data
    'R': get_phd_param('r', 300, int), # 300 the old data
    'beta': get_phd_param('beta', 1e-5, float), # 1e-5 the old data
    'lambda_c_rfdth': get_phd_param('lambda_c_rfdth', 0.005, float), # 0.005 the old data
    'lambda_c': get_phd_param('lambda_c', 1e-5, float) # 1e-5 the old data
}

# Check if any parameters were loaded from environment
env_params_loaded = any(f'PHD_{k.upper()}' in os.environ for k in _phd_params.keys())

if env_params_loaded:
    print("[PHD FILTER] Loaded parameters from environment:")
    for key, value in _phd_params.items():
        env_key = f'PHD_{key.upper()}'
        if env_key in os.environ:
            print(f"  {key}: {value} (from {env_key})")
        else:
            print(f"  {key}: {value} (default)")
else:
    print("[PHD FILTER] Using default parameters (no environment variables set)")

global lat_lon_target_drone_list
global lat_lon_target_drone_list_gt

phd_mode = "radar"

def signal_handler(sig, frame):
    """Handles termination signals (e.g., Ctrl+C) gracefully."""
    print('Signal handler: Caught termination signal, shutting down...')
    # Import here to avoid circular imports
    from f_util_RF import request_shutdown, cleanup_matplotlib
    request_shutdown()
    cleanup_matplotlib()
    print('Graceful shutdown completed.')
    print('Saving results to files...')

    # Save to mat files
    if 'lat_lon_target_drone_list' in globals() and lat_lon_target_drone_list is not None:
        try:
            mdic_est = {"PHDFILTER_estimation_exp": lat_lon_target_drone_list, "label": "experimentPHDFILTER3"}
            output_path = get_output_path("PHDFILTER_estimation_linear.mat")
            savemat(output_path, mdic_est)
            print(f"✓ Saved {len(lat_lon_target_drone_list)} estimates to {output_path}")
        except Exception as e:
            print(f"Error saving estimation data: {e}")
    else:
        print("Warning: Estimation data is not defined or is None. Skipping save.")

    if 'lat_lon_target_drone_list_gt' in globals() and lat_lon_target_drone_list_gt is not None:
        try:
            mdic_gt = {"PHDFILTER_GT3": lat_lon_target_drone_list_gt, "label": "experimentPHDFILTERGT3"}
            output_path = get_output_path("PHDFILTER_ground_truth2_linear.mat")
            savemat(output_path, mdic_gt)
            print(f"✓ Saved {len(lat_lon_target_drone_list_gt)} ground truth points to {output_path}")
        except Exception as e:
            print(f"Error saving ground truth data: {e}")
    else:
        print("Warning: Ground truth data is not defined or is None. Skipping save.")

    # Save estimated lat/lon to txt file
    if 'lat_lon_target_drone_list' in globals() and lat_lon_target_drone_list is not None:
        try:
            output_path = get_output_path('drone_estimates_lat_lon.txt')
            with open(output_path, 'w') as f:
                f.write("latitude,longitude\n")  # Header
                for lat, lon in lat_lon_target_drone_list:
                    if lat is not None and lon is not None:
                        f.write(f"{lat:.8f},{lon:.8f}\n")
            print(f"✓ Saved {len(lat_lon_target_drone_list)} estimates to {output_path}")
        except Exception as e:
            print(f"Error saving txt estimation data: {e}")
    else:
        print("Warning: Estimation data is not defined or is None. Skipping txt save.")

    # Save final calculated measurements CSV
    print('Saving calculated measurements to CSV file...')
    if 'calculated_measurements_data' in globals() and len(calculated_measurements_data) > 0:
        try:
            import pandas as pd
            df_calc = pd.DataFrame(calculated_measurements_data)
            output_csv_path = get_output_path('range_doppler_distances_simulated.csv')
            df_calc.to_csv(output_csv_path, index=False)
            print(f"✓ Saved {len(calculated_measurements_data)} calculated measurements to {output_csv_path}")
            
            # Print summary
            print("\n=== Calculated Measurements Summary ===")
            print(f"Range (calculated): {df_calc['range_calculated_m'].mean():.2f}m avg, {df_calc['range_calculated_m'].std():.2f}m std")
            print(f"Doppler (calculated): {df_calc['doppler_calculated_hz'].mean():.2f}Hz avg, {df_calc['doppler_calculated_hz'].std():.2f}Hz std")
            print(f"Distance from camera (calculated): {df_calc['distance_from_camera_calculated_m'].mean():.2f}m avg, {df_calc['distance_from_camera_calculated_m'].std():.2f}m std")
        except Exception as e:
            print(f"Error saving calculated measurements CSV: {e}")
    else:
        print("Warning: No calculated measurement data to save.")

    print('results saved.')
    sys.exit(0)

# Register signal handlers for interrupts
signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
signal.signal(signal.SIGTERM, signal_handler)  # Termination signal

def load_doa_txt(file_doa):
    """Load RX2 DOA file: rows like [timestamp, theta1_deg, theta2_deg, ...]."""
    rows = []
    with open(file_doa, 'r') as f:
        for line in f:
            if line.strip():
                # Support both comma and space separated values
                parts = [p for p in re.split(r'[\s,]+', line.strip()) if p]
                rows.append([float(x) for x in parts])
    doa_data = np.asarray(rows, dtype=float)  # shape (K, 1+T)
    return doa_data

def load_range_txt(file_rng):
    """Load RX2 range file: rows like [timestamp, r2_1, r2_2, ...]."""
    rows = []
    with open(file_rng, 'r') as f:
        for line in f:
            if line.strip():
                # Support both comma and space separated values
                parts = [p for p in re.split(r'[\s,]+', line.strip()) if p]
                rows.append([float(x) for x in parts])
    rng_data = np.asarray(rows, dtype=float)  # shape (K3, 1+T3)
    return rng_data

def ensure_range_file(file_rng, num_samples=200, num_targets=1,
                      start_timestamp_ms=0.0, dt_ms=200.0,
                      base_ranges=None, noise_std=0.75):
    """
    Generate a synthetic rangefinder file if one does not already exist.
    Produces rows formatted as: timestamp_ms, r2_1, r2_2, ...
    """
    path = Path(file_rng)
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    if base_ranges is None:
        # Spread targets between 25 m and 65 m by default
        base_ranges = np.linspace(25.0, 65.0, num_targets)

    with path.open('w') as f:
        for idx in range(num_samples):
            timestamp = start_timestamp_ms + idx * dt_ms
            row = [f"{timestamp:.1f}"]
            phase = 0.15 * idx
            for tgt_idx in range(num_targets):
                base = base_ranges[tgt_idx % len(base_ranges)]
                variation = 4.0 * np.sin(phase + tgt_idx * 0.6)
                noisy_range = base + variation + np.random.normal(0.0, noise_std)
                row.append(f"{noisy_range:.3f}")
            f.write(",".join(row) + "\n")

# Generate synthetic rangefinder data only if needed for simulation mode
# This does NOT interfere with real data loading in real_data_flag=1 mode
default_range_file = os.environ.get('OUTPUT_RANGE_FILE', 'rx2_range_values.txt')
synthetic_targets = max(1, int(float(os.environ.get('SIM_RANGE_NUM_TARGETS', '1'))))
ensure_range_file(default_range_file, num_targets=synthetic_targets)

def build_rfd_range_Zlist(rec1_data, rng2_data, num_targets):
    """
    Build z_list_3xMk[k] with columns [r1, f1, r2] (meters, Hz, meters).
    - rec1_data[k] = [t, D1, R1, D2, R2, ...]  (same as today)
    - rng2_data[k] = [t, r2_1, r2_2, ...]      (rangefinder @ RX2)
    We pair targets by index (1..num_targets).
    """
    K = min(rec1_data.shape[0], rng2_data.shape[0])
    z_list_3xMk = []
    T_rngrow = rng2_data.shape[1] - 1
    T = int(min(num_targets, T_rngrow))
    if T <= 0:
        raise ValueError(f"Range file has no target columns (got {T_rngrow}); num_targets={num_targets}")

    for k in range(K):
        row1 = rec1_data[k]   # [t, D1, R1, D2, R2, ...]
        rowr = rng2_data[k]   # [t, r2_1, r2_2, ...]
        r1_list, f1_list, r2_list = [], [], []
        for i in range(T):
            d_col = 2*i + 1  # D_i
            r_col = 2*i + 2  # R_i
            f1_list.append(row1[d_col])
            r1_list.append(row1[r_col])
            r2_list.append(rowr[1+i])

        Zk = np.vstack((np.asarray(r1_list, float),
                        np.asarray(f1_list, float),
                        np.asarray(r2_list, float)))  # (3, T)
        good = np.all(np.isfinite(Zk), axis=0)
        z_list_3xMk.append(Zk[:, good])

    return z_list_3xMk

    """Load RX2 DOA file: rows like [timestamp, theta1_deg, theta2_deg, ...]."""
    rows = []
    with open(file_doa, 'r') as f:
        for line in f:
            if line.strip():
                rows.append([float(x.strip()) for x in line.strip().split(' ')])
    doa_data = np.asarray(rows, dtype=float)  # shape (K3, 1+T3)
    return doa_data

def build_rfd_theta_Zlist(rec1_data, doa_data, num_targets):
    """
    Build a list z_list_3xMk where z_list_3xMk[k] has shape (3, M_k) with columns [r, fd, theta_rad].
    - rec1_data[k] = [t, D1, R1] (single target: timestamp, doppler, range)
    - doa_data[k]  = [t, theta1_deg] (single target: timestamp, angle in degrees)
    We pair by matching timestamps within 1000ms tolerance.
    """
    z_list_3xMk = []

    print(f"[DEBUG] rec1_data shape: {rec1_data.shape}, doa_data shape: {doa_data.shape}")
    print(f"[DEBUG] First radar row: {rec1_data[0]}")
    print(f"[DEBUG] First DOA row: {doa_data[0]}")

    # Check actual data format
    if rec1_data.shape[1] != 3:
        raise ValueError(f"Expected rec1_data to have 3 columns [t, doppler, range], got {rec1_data.shape[1]}")

    if doa_data.shape[1] != 2:
        raise ValueError(f"Expected doa_data to have 2 columns [t, angle], got {doa_data.shape[1]}")

    # Match radar and DOA measurements by timestamp
    matched_count = 0
    skipped_count = 0

    for k in range(rec1_data.shape[0]):
        row1 = rec1_data[k]   # [timestamp, doppler, range]
        t1 = row1[0]
        doppler = row1[1]
        range_val = row1[2]

        # Skip if range is zero (no detection)
        if range_val == 0.0:
            skipped_count += 1
            continue

        # Find closest DOA timestamp within 1000ms
        time_diffs = np.abs(doa_data[:, 0] - t1)
        min_idx = np.argmin(time_diffs)

        if time_diffs[min_idx] > 500:  # skip if no match within 1 second
            skipped_count += 1
            continue

        rowd = doa_data[min_idx]    # [timestamp, angle_deg]
        angle_deg = rowd[1]

        # Add 150 degrees offset for antenna orientation correction
        angle_deg_corrected = angle_deg + 150

        # Convert to radians and wrap to [-π, π]
        angle_rad = np.deg2rad(angle_deg_corrected)
        angle_rad = (angle_rad + np.pi) % (2*np.pi) - np.pi

        # Build measurement vector [range, doppler, angle]
        Zk = np.array([[range_val],
                       [doppler],
                       [angle_rad]])  # (3, 1)

        # Check for valid measurements
        if np.all(np.isfinite(Zk)):
            z_list_3xMk.append(Zk)
            matched_count += 1
        else:
            skipped_count += 1

    print(f"[DEBUG] Matched {matched_count} measurements, skipped {skipped_count}")
    if matched_count > 0:
        print(f"[DEBUG] Sample measurement 0: r={z_list_3xMk[0][0,0]:.2f}m, fd={z_list_3xMk[0][1,0]:.2f}Hz, θ={np.rad2deg(z_list_3xMk[0][2,0]):.2f}°")

    if matched_count == 0:
        raise ValueError("No valid measurements matched! Check timestamp synchronization and data quality.")

    return z_list_3xMk


def generate_lat_lon(x_est, y_est, rx1x, rx1y,j):
    x_drone = rx1x + x_est
    y_drone = rx1y + y_est
    # Convert drone's Cartesian coordinates back to latitude and longitude
    #
    # latitude_drone, longitude_drone = cartesian_to_lat_lon(x_drone
    # , y_drone)'
    # latitude_drone, longitude_drone = cartesian_to_lat_lon(x_drone
    # , y_drone)
    latitude_drone, longitude_drone = cartesian_to_lat_lon(x_drone, y_drone)
    latitude_drone = rx1.lat + latitude_drone
    longitude_drone = rx1.lon + longitude_drone

    lat_lon_target_drone_list.append([latitude_drone, longitude_drone])
    print(f" Agent {j} estimated location is:")
    print("Drone's latitude:", latitude_drone)
    print("Drone's longitude:", longitude_drone)
    # Proceed with the rest of the code that uses x_est
    return latitude_drone, longitude_drone

def generate_lat_lon2(x_est, y_est, rx1x, rx1y,j):
    """Generate lat/lon for ground truth positions - DO NOT append to estimates list"""
    x_drone = rx1x + x_est
    y_drone = rx1y + y_est
    # Convert drone's Cartesian coordinates back to latitude and longitude
    #
    # latitude_drone, longitude_drone = cartesian_to_lat_lon(x_drone
    # , y_drone)'
    # latitude_drone, longitude_drone = cartesian_to_lat_lon(x_drone
    # , y_drone)
    latitude_drone, longitude_drone = cartesian_to_lat_lon(x_drone, y_drone)
    latitude_drone = rx1.lat + latitude_drone
    longitude_drone = rx1.lon + longitude_drone

    # BUG FIX: DO NOT append to estimates list here! This is ground truth data.
    # The caller (lines 1101 & 1105) correctly appends to lat_lon_target_drone_list_gt
    # lat_lon_target_drone_list.append([latitude_drone, longitude_drone])  # REMOVED - was polluting estimates!
    print(f" Agent {j} gt location is:")
    print("Drone's latitude:", latitude_drone)
    print("Drone's longitude:", longitude_drone)
    # Proceed with the rest of the code that uses x_est
    return latitude_drone, longitude_drone

# convert the estimated x and y from meters to lat lon values
def cartesian_to_lat_lon(x, y):
    R = 6371000  # Earth radius in meters
    lon = math.degrees(x / R)
    lat = math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)
    return lat, lon

# convert lat lon back to cartesian meters
def lat_lon_to_cartesian(lat, lon):
    R = 6371000  # Earth radius in meters
    x = R * math.radians(lon)
    y = R * math.log(math.tan(math.pi/4 + math.radians(lat)/2))
    return x, y

def calculate_euclidean_distance(x1, y1, x2, y2):
    """Calculate Euclidean distance between two points in meters"""
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def write_radar_measurements_to_file(filename, range_values, shift_values):
    with open(filename, 'w') as file:
        for r, s in zip(range_values, shift_values):
            file.write(f"{r},{s}\n") # example to write     write_radar_measurements_to_file('TruePositives_radar_post_processing_receiver2_2nd_dataset_095110.txt', range_values_receiver1, shift_values_receiver1)



def real_data_collection():
    rec1_data=[]
    # rec2_data=[]
    file1 = os.environ.get('OUTPUT_DATA_FILE', 'data_collected_radar_single_longer.txt')  #++++ data_collected_radar_single3.txt
    # file2 = "multi_target_rec2.txt"
    #file1 = "GPNS12_15_37_rec1"
    #file2 = "GPNS12_15_37_rec2"
    #TruePositives_radar_post_processing_receiver2_2nd_dataset_095110.txt
    #TruePositives_radar_post_processing_receiver1_2nd_datasetn115110.txt


    #'C:/Users/souli/Downloads/ekf_withvision/phd_filter_particles_phd_ground_truth/data_radar_real_experiments/GPNS12_15_37_rec1' # old exp

    #'C:/Users/souli/Downloads/ekf_withvision/phd_filter_particles_phd_ground_truth/data_radar_real_experiments/GPNS12_15_37_rec2'

    #C:/Users/souli/Downloads/ekf_withvision/phd_filter_particles_phd_ground_truth/new_gt_data/Radar_Data_TXT/GPNS_receiver1_09_13_32.txt' new exp
    with open(file1, 'r') as file:
    #with open('./phd_filter_particles_phd_ground_truth/new_gt_data/Radar_Data_TXT/GPNS_receiver1_09_13_32.txt', 'r') as file:
        for line in file:
            if line.strip():
                parts = line.strip().split(',')
                try:
                    # Try to convert first value to float to detect headers
                    float(parts[0].strip())
                    values = [float(x.strip()) for x in parts]
                    rec1_data.append(values)
                except ValueError:
                    # Skip header lines that contain non-numeric data
                    continue


    # C:/Users/souli/Downloads/ekf_withvision/phd_filter_particles_phd_ground_truth/new_gt_data/Radar_Data_TXT/GPNS_receiver2_09_13_33.txt' new exp
    # C:/Users/souli/Downloads/ekf_withvision/phd_filter_particles_phd_ground_truth/data_radar_real_experiments/GPNS12_15_37_rec2 old exp
    # with open('TruePositives_radar_post_processing_Receiver_2.txt', 'r') as file:
    # with open(file2,'r') as file:
    # #with open('./phd_filter_particles_phd_ground_truth/new_gt_data/Radar_Data_TXT/GPNS_receiver2_09_13_33.txt', 'r') as file:
    #     for line in file:
    #         if line.strip():
    #             values = [float(x.strip()) for x in line.strip().split(',')]
    #             rec2_data.append(values)
    
    rec1_data = np.array(rec1_data)
    # rec2_data = np.array(rec2_data)

    # num_cols_rec1 = rec1_data.shape[1]
    # num_cols_rec2 = rec2_data.shape[1]
        
    # if num_cols_rec1 != num_cols_rec2:
    #     print(f"⚠️ Warning: Receiver files have different column counts: {num_cols_rec1} vs {num_cols_rec2}")
    #     print("   Using the minimum number of columns")
    #     num_cols = min(num_cols_rec1, num_cols_rec2)
    # else:
    #     num_cols = num_cols_rec1
    
    num_targets = (rec1_data.shape[1] - 1) // 2
    
    return rec1_data, num_targets


## radar values # Generates simulated data


def gettheradarmeasurements(time_interval, t, trg, trgx, trgy, trgz,rx1x,rx1y,rx1z,rx2x,rx2y,rx2z,txx,txy,txz,radarmlambda):

    t = t[time_interval[0]:time_interval[1]]
    trgx = trgx[time_interval[0]:time_interval[1]]
    trgy = trgy[time_interval[0]:time_interval[1]]
    trgz = trgz[time_interval[0]:time_interval[1]]

    # Validate sufficient data points
    if len(t) < 2:
        raise ValueError(
            f"Time interval [{time_interval[0]}, {time_interval[1]}] has insufficient data.\n"
            f"Only {len(t)} points available after slicing. Need at least 2 points.\n"
            f"Check that your time_interval is within the available trajectory data range."
        )

    trgvx = np.diff(trgx) / np.diff(t)
    trgvy = np.diff(trgy) / np.diff(t)
    trgvz = np.diff(trgz) / np.diff(t)

    # Safely append last velocity value
    if len(trgvx) > 0:
        trgvx = np.append(trgvx, trgvx[-1])
        trgvy = np.append(trgvy, trgvy[-1])
        trgvz = np.append(trgvz, trgvz[-1])
    else:
        raise ValueError("Velocity array is empty after np.diff()")

    R = np.array(([25, 0, 0, 0], [0, 25, 0, 0], [0, 0, 5, 0], [0, 0, 0, 5]))  # sensor uncer. Rbistatic1 Rbistatic2 FD1 FD2

    L1 = np.sqrt((rx1x - txx) ** 2 + (rx1y - txy) ** 2 + (rx1z - txz) ** 2)  # BASELINE +> distance from tx
    L1 = np.sqrt((rx1x - txx) ** 2 + (rx1y - txy) ** 2)  # BASELINE +> distance from tx no z

    L2 = np.sqrt((rx2x - txx) ** 2 + (rx2y - txy) ** 2 + (rx2z - txz) ** 2)
    L2 = np.sqrt((rx2x - txx) ** 2 + (rx2y - txy) ** 2) # no z


    R1 = np.sqrt((trgx - txx) ** 2 + (trgy - txy) ** 2 + (trgz - txz) ** 2)
    R1 = np.sqrt((trgx - txx) ** 2 + (trgy - txy) ** 2) # no z

    R21 = np.sqrt((trgx - rx1x) ** 2 + (trgy - rx1y) ** 2 + (trgz - rx1z) ** 2)
    R21 = np.sqrt((trgx - rx1x) ** 2 + (trgy - rx1y) ** 2) # no z

    R22 = np.sqrt((trgx - rx2x) ** 2 + (trgy - rx2y) ** 2 + (trgz - rx2z) ** 2)
    R22 = np.sqrt((trgx - rx2x) ** 2 + (trgy - rx2y) ** 2) #no z


    # Bistatic range & doppler
    r1 = R1 + R21 - L1
    r2 = R1 + R22 - L2

    fd1 = -1 / radar.mlambda * ((((trgx - txx) * trgvx + (trgy - txy) * trgvy + (trgz - txz) * trgvz) / np.sqrt(
        (trgx - txx) ** 2 + (trgy - txy) ** 2 + (trgz - txz) ** 2)) + (((trgx - rx1x) * trgvx + (
                trgy - rx1y) * trgvy + (trgz - rx1z) * trgvz) / np.sqrt(
        (trgx - rx1x) ** 2 + (trgy - rx1y) ** 2 + (trgz - rx1z) ** 2)))

    fd1 = -1 / radar.mlambda * ((((trgx - txx) * trgvx + (trgy - txy) * trgvy) / np.sqrt(
        (trgx - txx) ** 2 + (trgy - txy) ** 2)) + (((trgx - rx1x) * trgvx + (
                trgy - rx1y) * trgvy) / np.sqrt((trgx - rx1x) ** 2 + (trgy - rx1y) ** 2))) #no z


    fd2 = -1 / radar.mlambda * ((((trgx - txx) * trgvx + (trgy - txy) * trgvy + (trgz - txz) * trgvz) / np.sqrt(
        (trgx - txx) ** 2 + (trgy - txy) ** 2 + (trgz - txz) ** 2)) + (((trgx - rx2x) * trgvx + (
                trgy - rx2y) * trgvy + (trgz - rx2z) * trgvz) / np.sqrt(
        (trgx - rx2x) ** 2 + (trgy - rx2y) ** 2 + (trgz - rx2z) ** 2)))

    fd2 = -1 / radar.mlambda * ((((trgx - txx) * trgvx + (trgy - txy) * trgvy) / np.sqrt(
        (trgx - txx) ** 2 + (trgy - txy) ** 2)) + (((trgx - rx2x) * trgvx + (
                trgy - rx2y) * trgvy) / np.sqrt((trgx - rx2x) ** 2 + (trgy - rx2y) ** 2))) # no z

    # this has been done because we do not have the actual zs measurements (as more than one targets are obtained, not only the drone)


    z_s = np.empty((len(r1), 4))  # measurement model
    z_s[:, 0] = r1 + np.random.randn(len(r1)) * np.sqrt(R[0, 0])
    z_s[:, 1] = r2 + np.random.randn(len(r2)) * np.sqrt(R[1, 1])
    z_s[:, 2] = fd1 + np.random.randn(len(fd1)) * np.sqrt(R[2, 2])
    z_s[:, 3] = fd2 + np.random.randn(len(fd2)) * np.sqrt(R[3, 3])

    return z_s, r1, r2, fd1, fd2, trgvx, trgvy,trgvz, trgx,trgy,trgz

def vector_decimation(obj,d_factor):
    obj.x = obj.x[::d_factor]
    obj.y = obj.y[::d_factor]
    obj.z = obj.z[::d_factor]

# based on the users input the class must have 1-2-3 or more agents
class emptyobject:
  def __init__(self):
    self.agent1 = []
    self.agent2 = []
    self.agent3 = []


class obj:
    pass

simulatedGT=emptyobject()


radar = obj()



radar.fc = 546e6
radar.fs = 8e6
radar.mlambda = constants.speed_of_light / radar.fc



tx  = obj()
rx1 = obj()
rx2 = obj()
trg = obj()



tx.lat = 35.163784     # deg ## transmiter location
tx.lon = 33.392512     # deg
tx.alt = 171 + 20      # meters


rx1.lat = 35.14553     # deg # receiver 1 location 33.4097182 
rx1.lon = 33.40967     # deg
rx1.alt = 143 + 15 

rx2.lat = 35.1455571     # deg # receiver 1 location
rx2.lon = 33.4097578     # deg
rx2.alt = 143 + 15       # meters

#rx2.lat = 35.144668     # deg # receiver 2 location
#rx2.lon = 33.409191     # deg
#rx2.alt = 141 + 20      # meters



def choose_and_read_csv(file1, file2):
    # Randomly choose between file1 and file2
    chosen_file = random.choice([file1, file2])

    return chosen_file


# Example usage:
#file1 = 'dronedata2.csv'
#file2 = 'dronedata4.csv'
file1 = './file1Data_longer_dist1.csv' # file1Data2.csv
file2 = './file1Data_longer_dist1.csv' # file1Data2.csv

#file1 = './phd_filter_particles_phd_ground_truth/14-28-02.csv'
# file2 = './phd_filter_particles_phd_ground_truth/new_gt_data/12_08_55.csv' # ++++ new data



#file1="dronedataTF_PHD2.csv" # interval for that 230,330 (this is for the transformer-based estimation data)
#file2="dronedataTF_PHD2.csv"
#file1="dronedata.csv" # interval for that 230,330 (this is for the transformer-based estimation data)
#file2="dronedata.csv"

#file1="dronedataTF_PHD.csv" # interval for that 230,330 (this is for the transformer-based estimation data)
#file2="dronedataTF_PHD.csv"

chosen_file=choose_and_read_csv(file1, file2)
print(chosen_file)
print("creating trajectories...")


# dronedata2 kai dronedata4 ta kala datasets
#dronePath = droneGrTruth('dronedata2.csv',rx1.lat,rx1.lon,rx1.alt) ## to height ine sto DJIFLIGHTRECORD tp  OSD.heightMax [ft]
dronePath = droneGrTruth(chosen_file,rx1.lat,rx1.lon,rx1.alt) ## to height ine sto DJIFLIGHTRECORD tp  OSD.heightMax [ft]

t = dronePath.t




trg.x, trg.y, trg.z = dronePath.trgXYZ()
tx.x,  tx.y,  tx.z  = dronePath.ObjXYZ(tx.lat,tx.lon,tx.alt)
rx1.x, rx1.y, rx1.z = dronePath.ObjXYZ(rx1.lat,rx1.lon,rx1.alt)
rx2.x, rx2.y, rx2.z = dronePath.ObjXYZ(rx2.lat,rx2.lon,rx2.alt)


decimationFactor = 1# what is the use of that ? 0.1 (to step time) oi metrisis tou csv ara ana 10 gia 1s 10 

real_data_flag = 1

customized_data_flag = 0
if customized_data_flag==1:
    random_numberx = random.randint(-21, 40)
    random_numbery = random.randint(-21, 40)
else:
    random_numberx=0
    random_numbery=0


# changing trg.x trg.y change the position of each simulated target
t = t[::decimationFactor]
trg.x = trg.x[::decimationFactor] + random_numberx
trg.y = trg.y[::decimationFactor] + random_numbery
trg.z = trg.z[::decimationFactor]

# Define the list to store the results  ** for user input for loop block
# Get the number of time intervals from the user
num_intervals = 1

# Initialize an empty list to store time intervals
time_intervals = []

# Loop to get each time interval from the user
for i in range(num_intervals):
    # interval_str = input(f"Enter time interval {i + 1} (start,end) separated by comma: ")
    # interval_start, interval_end = map(int, interval_str.split(','))
    #time_intervals.append((460, 800)) #480 file1data.csv
    time_intervals.append((1, 41)) #480 file1data.csv

results=[]

# hardcoded time intervals
#time_interval = [200,300] # 200,300

#time_interval2 = [35,135] # to simulate 2nd target

#time_interval3 = [90,190] # to simulate 2nd target

# Define the list of time intervals
#time_intervals = [time_interval, time_interval2, time_interval3] hardcoded list of time intervals

# Iterate through each time interval
for interval in time_intervals:
    # Get the radar measurements for the current time interval
    z_s, r1, r2, fd1, fd2, trgvx, trgvy, trgvz, trgx, trgy, trgz = gettheradarmeasurements(interval, t, trg, trg.x,
                                                                                           trg.y, trg.z, rx1.x, rx1.y,
                                                                                           rx1.z, rx2.x, rx2.y, rx2.z,
                                                                                           tx.x, tx.y, tx.z,
                                                                                           radar.mlambda)

    # Append the results to the list
    results.append((z_s, r1, r2, fd1, fd2, trgvx, trgvy, trgvz, trgx, trgy, trgz))

# Unpack the results
if len(time_intervals)==1:
    z_s, r1, r2, fd1, fd2, trgvx1, trgvy1, trgvz1, trgx1, trgy1, trgz1 = results[0]
elif len(time_intervals)==2:
    z_s, r1, r2, fd1, fd2,trgvx1,trgvy1,trgvz1,trgx1,trgy1,trgz1 = results[0]
    z_s2, r12, r22, fd12, fd22,trgvx2,trgvy2,trgvz2,trgx2,trgy2,trgz2 = results[1]
elif len(time_intervals)==3:
    z_s, r1, r2, fd1, fd2,trgvx1,trgvy1,trgvz1,trgx1,trgy1,trgz1 = results[0]
    z_s2, r12, r22, fd12, fd22,trgvx2,trgvy2,trgvz2,trgx2,trgy2,trgz2 = results[1]
    z_s3, r13, r23, fd13, fd23,trgvx3,trgvy3,trgvz3,trgx3,trgy3,trgz3 = results[2]
elif len(time_intervals)==4:
    z_s, r1, r2, fd1, fd2,trgvx1,trgvy1,trgvz1,trgx1,trgy1,trgz1 = results[0]
    z_s2, r12, r22, fd12, fd22,trgvx2,trgvy2,trgvz2,trgx2,trgy2,trgz2 = results[1]
    z_s3, r13, r23, fd13, fd23,trgvx3,trgvy3,trgvz3,trgx3,trgy3,trgz3 = results[2]
    z_s4, r14, r24, fd14, fd24,trgvx4,trgvy4,trgvz4,trgx4,trgy4,trgz4 = results[3]




# prior the for loop block
#time_interval = [630,750] # 50s 750-800 ,700-750 630-700

#time_interval = [200,300] # 200,300 *

#time_interval2 = [35,135] # to simulate 2nd target *

#time_interval3 = [90,190] # to simulate 2nd target *



## prior the for loop block

#z_s, r1, r2, fd1, fd2,trgvx1,trgvy1,trgvz1,trgx1,trgy1,trgz1 = gettheradarmeasurements(time_interval,t,trg,trg.x,trg.y,trg.z,rx1.x,rx1.y,rx1.z,rx2.x,rx2.y,rx2.z,tx.x,tx.y,tx.z,radar.mlambda)

#z_s2, r12, r22, fd12, fd22,trgvx2,trgvy2,trgvz2,trgx2,trgy2,trgz2 = gettheradarmeasurements(time_interval2,t,trg,trg.x,trg.y,trg.z,rx1.x,rx1.y,rx1.z,rx2.x,rx2.y,rx2.z,tx.x,tx.y,tx.z,radar.mlambda)


#z_s3, r13, r23, fd13, fd23,trgvx3,trgvy3,trgvz3,trgx3,trgy3,trgz3 = gettheradarmeasurements(time_interval3,t,trg,trg.x,trg.y,trg.z,rx1.x,rx1.y,rx1.z,rx2.x,rx2.y,rx2.z,tx.x,tx.y,tx.z,radar.mlambda)


#time_interval2 = [640,690]

#z_s, r1, r2, fd1, fd2,trg.vx,trg.vy,trg.vz,trg.x,trg.y,trg.z = gettheradarmeasurements(time_interval,t,trg,trg.x,trg.y,trg.z,rx1.x,rx1.y,rx1.z,rx2.x,rx2.y,rx2.z,tx.x,tx.y,tx.z,radar.mlambda)



## radar measurements
# Create target model with GRID SEARCH parameters
#PRint all variables
print(f'sigma_v: {_phd_params["sigma_v"]}')
print(f'std_range: {_phd_params["std_range"]}')
print(f'std_doppler: {_phd_params["std_doppler"]}')
print(f'std_range_rf: {_phd_params["std_range_rf"]}')
print(f'R: {_phd_params["R"]}')
print(f'beta: {_phd_params["beta"]}')
print(f'lambda_c_rfdth: {_phd_params["lambda_c_rfdth"]}')
print(f'lambda_c: {_phd_params["lambda_c"]}')
print(f'J_max: {_phd_params["J_max"]}')
print(f'J_target: {_phd_params["J_target"]}')

model = f_util_rf.Gen_Target_Model(
    sigma_v=_phd_params['sigma_v'],
    std_range=_phd_params['std_range'],
    std_doppler=_phd_params['std_doppler'],
    std_range_rf=_phd_params['std_range_rf'],
    R=_phd_params['R'],
    beta=_phd_params['beta'],
    lambda_c_rfdth=_phd_params['lambda_c_rfdth'],
    lambda_c=_phd_params['lambda_c']
)

#-------
# Function to create radar truth data
def create_radar_truth_data(trgx, trgvx, trgy, trgvy):
    radar_truth = []
    for i in range(len(trgx)):
        temp = np.array([trgx[i], trgvx[i], trgy[i], trgvy[i]])
        b = temp.reshape(-1, 1)
        radar_truth.append([b, b])
    return radar_truth


# Define the number of simulations
num_simulations = len(time_intervals)

# Define lists to store radar truth data for each simulation
radar_truth_data = []

# Iterate over each simulation
for sim_num in range(1, num_simulations + 1):
    trgx_data = globals()["trgx{}".format(sim_num)]
    trgvx_data = globals()["trgvx{}".format(sim_num)]
    trgy_data = globals()["trgy{}".format(sim_num)]
    trgvy_data = globals()["trgvy{}".format(sim_num)]

    # Create radar truth data for the current simulation
    radar_truth = create_radar_truth_data(trgx_data, trgvx_data, trgy_data, trgvy_data)

    # Append radar truth data to the list
    radar_truth_data.append(radar_truth)

# Assign radar truth data to simulatedGT agent attributes
for i, radar_truth in enumerate(radar_truth_data):
    setattr(simulatedGT, "agent{}".format(i + 1), radar_truth)


if num_simulations==1:
    Radar_truth = radar_truth_data[0]
elif num_simulations==2:
    Radar_truth = radar_truth_data[0]
    Radar_truth2 = radar_truth_data[1]
elif num_simulations==3:
    Radar_truth = radar_truth_data[0]
    Radar_truth2 = radar_truth_data[1]
    Radar_truth3 = radar_truth_data[2]
else:
    Radar_truth = radar_truth_data[0]
    Radar_truth2 = radar_truth_data[1]
    Radar_truth3 = radar_truth_data[2]
    Radar_truth4 = radar_truth_data[3]




truth = Radar_truth

if num_simulations==1:
    radar_measurements1 = np.array([r1, fd1])
    radar_measurements2 = np.array([r2, fd2])
    zradar_measurements = np.vstack(
        (radar_measurements1, radar_measurements2))  # here we have to replace with real data from passive radars
    target_radar_gt = np.array([trgx1, trgy1])
elif num_simulations==2:
    radar_measurements1 = np.array([r1, fd1])
    radar_measurements2 = np.array([r2, fd2])
    zradar_measurements = np.vstack(
        (radar_measurements1, radar_measurements2))  # here we have to replace with real data from passive radars
    target_radar_gt = np.array([trgx1, trgy1])

    radar_measurements12 = np.array([r12, fd12])
    radar_measurements22 = np.array([r22, fd22])
    zradar_measurements2 = np.vstack(
        (radar_measurements12, radar_measurements22))  # here we have to replace with real data from passive radars
    target_radar_gt2 = np.array([trgx2, trgy2])
elif num_simulations == 3:
    radar_measurements1 = np.array([r1, fd1])
    radar_measurements2 = np.array([r2, fd2])
    zradar_measurements = np.vstack(
        (radar_measurements1, radar_measurements2))  # here we have to replace with real data from passive radars
    target_radar_gt = np.array([trgx1, trgy1])

    radar_measurements12 = np.array([r12, fd12])
    radar_measurements22 = np.array([r22, fd22])
    zradar_measurements2 = np.vstack(
        (radar_measurements12, radar_measurements22))  # here we have to replace with real data from passive radars
    target_radar_gt2 = np.array([trgx2, trgy2])

    radar_measurements13 = np.array([r13, fd13])
    radar_measurements23 = np.array([r23, fd23])
    zradar_measurements3 = np.vstack(
        (radar_measurements13, radar_measurements23))  # here we have to replace with real data from passive radars
    target_radar_gt3 = np.array([trgx3, trgy3])
else:
    radar_measurements1 = np.array([r1, fd1])
    radar_measurements2 = np.array([r2, fd2])
    zradar_measurements = np.vstack(
        (radar_measurements1, radar_measurements2))  # here we have to replace with real data from passive radars
    target_radar_gt = np.array([trgx1, trgy1])

    radar_measurements12 = np.array([r12, fd12])
    radar_measurements22 = np.array([r22, fd22])
    zradar_measurements2 = np.vstack(
        (radar_measurements12, radar_measurements22))  # here we have to replace with real data from passive radars
    target_radar_gt2 = np.array([trgx2, trgy2])

    radar_measurements13 = np.array([r13, fd13])
    radar_measurements23 = np.array([r23, fd23])
    zradar_measurements3 = np.vstack(
        (radar_measurements13, radar_measurements23))  # here we have to replace with real data from passive radars
    target_radar_gt3 = np.array([trgx3, trgy3])

    radar_measurements14 = np.array([r14, fd14])
    radar_measurements24 = np.array([r24, fd24])
    zradar_measurements4 = np.vstack(
        (radar_measurements14, radar_measurements24))  # here we have to replace with real data from passive radars
    target_radar_gt4 = np.array([trgx4, trgy4])


# for real data collected by the radars

def create_multi_target_measurements(rec1_data, rec2_data, num_targets):
    """
    Create per-target measurements grouped by receiver as [[range, shift], [range, shift]].

    Input per receiver row: [timestamp, doppler1, range1, doppler2, range2, ...]
    - Target i uses: doppler_i (col 2*i-1) and range_i (col 2*i)
    - Timestamp (col 0) is ignored

    Output: dict mapping 'target{i}' -> array shaped (2, 2, T)
    - Axis 0: receiver (0 = rec1, 1 = rec2)
    - Axis 1: [0] range, [1] shift/doppler
    - Axis 2: time index
    """
    print("🔧 STRUCTURING MULTI-TARGET MEASUREMENTS AS [[range, shift],[range, shift]]")
    print(f"   🎯 Dynamically creating measurements for {num_targets} targets")

    min_samples = min(len(rec1_data), len(rec2_data))
    print(f"   Processing {min_samples} time steps")

    # Create measurements dictionary for variable number of targets
    target_measurements = {}

    for target_id in range(num_targets):
        # (receiver, [range, shift], time)
        target_measurements[f'target{target_id+1}'] = np.zeros((2, 2, min_samples))

    for k in range(min_samples):
        # Data format: [timestamp, doppler1, range1, doppler2, range2, ...]
        # Target i uses: doppler_i (col 2*i-1) and range_i (col 2*i)

        for target_id in range(num_targets):
            doppler_col = 2 * target_id + 1  # Column for doppler_i
            range_col = 2 * target_id + 2    # Column for range_i

            target_key = f'target{target_id+1}'

            # [[R1, D1], [R2, D2]] at time k
            target_measurements[target_key][0, 0, k] = rec1_data[k, range_col]    # R1
            target_measurements[target_key][0, 1, k] = rec1_data[k, doppler_col]  # D1
            target_measurements[target_key][1, 0, k] = rec2_data[k, range_col]    # R2
            target_measurements[target_key][1, 1, k] = rec2_data[k, doppler_col]  # D2

    # Print measurement shapes
    for target_id in range(num_targets):
        target_key = f'target{target_id+1}'
        print(f"   ✅ Target {target_id+1} measurements shape: {target_measurements[target_key].shape}")
    print("   📏 Each target: (2, 2, T) => [[R1, D1], [R2, D2]]")

    # Show sample measurements for first few targets
    if min_samples > 0:
        print("   📊 Sample (step 0) - Data Interpretation:")

        # Show raw data format
        raw_rec1_str = f"timestamp={rec1_data[0,0]:.1f}"
        raw_rec2_str = f"timestamp={rec2_data[0,0]:.1f}"
        for target_id in range(min(num_targets, 3)):  # Show max 3 targets for readability
            doppler_col = 2 * target_id + 1
            range_col = 2 * target_id + 2
            raw_rec1_str += f", doppler{target_id+1}={rec1_data[0,doppler_col]:.1f}, range{target_id+1}={rec1_data[0,range_col]:.1f}"
            raw_rec2_str += f", doppler{target_id+1}={rec2_data[0,doppler_col]:.1f}, range{target_id+1}={rec2_data[0,range_col]:.1f}"
        if num_targets > 3:
            raw_rec1_str += ", ..."
            raw_rec2_str += ", ..."

        print(f"      Raw rec1: [{raw_rec1_str}]")
        print(f"      Raw rec2: [{raw_rec2_str}]")

        print("   📊 Structured Measurements (step 0):")
        for target_id in range(min(num_targets, 3)):  # Show max 3 targets for readability
            target_key = f'target{target_id+1}'
            R1, D1 = target_measurements[target_key][0, :, 0]
            R2, D2 = target_measurements[target_key][1, :, 0]
            print(f"      Target {target_id+1}: Rec1=[{R1:.1f}m, {D1:.1f}Hz], Rec2=[{R2:.1f}m, {D2:.1f}Hz]")
        if num_targets > 3:
            print(f"      ... and {num_targets-3} more targets")

        # Show measurement ranges for tracking area sizing
        all_ranges = []
        all_dopplers = []
        for target_id in range(num_targets):
            target_key = f'target{target_id+1}'
            all_ranges.extend(target_measurements[target_key][:, 0, :].flatten())  # both recs, all times
            all_dopplers.extend(target_measurements[target_key][:, 1, :].flatten())

        all_ranges = np.array(all_ranges)
        all_dopplers = np.array(all_dopplers)
        print(f"   📊 Range spread: {np.min(all_ranges):.1f} to {np.max(all_ranges):.1f} meters")
        print(f"   📊 Doppler spread: {np.min(all_dopplers):.1f} to {np.max(all_dopplers):.1f} Hz")

    return target_measurements, num_targets

if real_data_flag==1:
    print("collecting real data")
    rec1_data, num_targets=real_data_collection()
    print(f"range1.shape  {rec1_data.shape} Targets: {num_targets}")
    # radar_measurements1b = rec1_data
    # radar_measurements2b = rec2_data
    # measruments_dict, _ = create_multi_target_measurements(rec1_data, rec2_data, num_targets) 
    # print(measruments_dict)
    # zradar_measurements = np.vstack((radar_measurements1b, radar_measurements2b))
    # zradar_measurements = measruments_dict

    
    # --- Rangefinder substitution (RX2 range instead of DOA) ---
    USE_RX2_RANGE_REAL = bool(int(os.environ.get('USE_RX2_RANGE_REAL', '1')))  # default to rangefinder mode
    if USE_RX2_RANGE_REAL:
        file_rng = os.environ.get('OUTPUT_RANGE_FILE', 'rx2_range_values_longer1.txt')  # <-- set actual path ++++ # rx2_range_values3.txt

        # Ensure we're using REAL data, not synthetic data
        from pathlib import Path
        if not Path(file_rng).exists():
            raise FileNotFoundError(f"Real range finder data file not found: {file_rng}. "
                                  f"Make sure you have real measurement data, not synthetic data.")

        # Check if this might be a synthetic file (basic heuristic)
        with open(file_rng, 'r') as f:
            first_line = f.readline().strip()
            if not first_line or len(first_line.split(',')) < 2:
                raise ValueError(f"Range finder file {file_rng} appears to be malformed or synthetic. "
                               f"Expected format: timestamp,distance")

        rng2_data = load_range_txt(file_rng)
        z_list_3xMk = build_rfd_range_Zlist(rec1_data, rng2_data, num_targets)
        zradar_measurements = z_list_3xMk
        phd_mode = "radar_rfd_rx2range_real"
        print(f"[INFO] Loaded {len(zradar_measurements)} [r1,f1,r2] triplets from REAL range finder data: {file_rng}")
    else:
        file_doa = os.environ.get('OUTPUT_DOA_FILE', 'doa_values2.txt')  # set your actual filename/path
        if not Path(file_doa).exists():
            raise FileNotFoundError(
                f"DOA measurement file '{file_doa}' not found. "
                "Set USE_RX2_RANGE_REAL=1 (default) to rely on rangefinder data or provide the DOA file.")
        doa_data = load_doa_txt(file_doa)
        z_list_3xMk = build_rfd_theta_Zlist(rec1_data, doa_data, num_targets)
        zradar_measurements = z_list_3xMk
        phd_mode = "radar_rfd_rx2doa_real"
        print(f"[INFO] Loaded {len(zradar_measurements)} valid measurements for tracking (DOA mode)")
    
else:
    print("no real data => prceed with simulation parameters")

## end of real-data block


#-------

# Create simulation hardcoded
'''Radar_truth=[]
for i in range(len(trgx1)):
    temp=np.array([trgx1[i],trgvx1[i],trgy1[i],trgvy1[i]])
    b = temp.reshape(-1, 1)
    Radar_truth.append([b,b])

truth = Radar_truth


#radar_truth_np=np.asarray(Radar_truth)
radar_measurements1= np.array([r1,fd1])
radar_measurements2= np.array([r2,fd2])
zradar_measurements=np.vstack((radar_measurements1,radar_measurements2)) # here we have to replace with real data from passive radars
target_radar_gt= np.array([trgx1,trgy1])


#create simulation 2

# Create simulation
Radar_truth2=[]
for i in range(len(trgx2)):
    temp2=np.array([trgx2[i],trgvx2[i],trgy2[i],trgvy2[i]])
    b2 = temp2.reshape(-1, 1)
    Radar_truth2.append([b2,b2])

truth2= Radar_truth2


#radar_truth_np=np.asarray(Radar_truth)
radar_measurements12= np.array([r12,fd12])
radar_measurements22= np.array([r22,fd22])
zradar_measurements2=np.vstack((radar_measurements12,radar_measurements22)) # here we have to replace with real data from passive radars
target_radar_gt2= np.array([trgx2,trgy2])


#create simulation 3

# Create simulation
Radar_truth3=[]
for i in range(len(trgx3)):
    temp3=np.array([trgx3[i],trgvx3[i],trgy3[i],trgvy3[i]])
    b3 = temp3.reshape(-1, 1)
    Radar_truth3.append([b3,b3])

truth3= Radar_truth3

simulatedGT.agent1=Radar_truth
simulatedGT.agent2=Radar_truth2
simulatedGT.agent3=Radar_truth3



#radar_truth_np=np.asarray(Radar_truth)
radar_measurements13= np.array([r13,fd13])
radar_measurements23= np.array([r23,fd23])
zradar_measurements3=np.vstack((radar_measurements13,radar_measurements23)) # here we have to replace with real data from passive radars
target_radar_gt3= np.array([trgx3,trgy3])'''


# Create Agents
nAgents = 3
nAgents = 1

u1 = np.ones((2, 1)) * 20
u2 = np.ones((2, 1)) * 80
u3=np.array([[180],[-150]]) # dronedata
u3=np.array([[100],[-95]]) # dronedata2

###****

# Step 1: Calculate midpoint
midpoint_x = (rx1.x + rx2.x) / 2
midpoint_y = (rx1.y + rx2.y) / 2

# Step 2: Calculate direction vector and normalize
direction_x = rx2.x - rx1.x
direction_y = rx2.y - rx1.y
norm = np.sqrt(direction_x**2 + direction_y**2)
direction_unit_x = direction_x / norm
direction_unit_y = direction_y / norm

# Step 3: Apply an offset along the direction vector
alpha = 2  # Offset magnitude
u_x = midpoint_x + alpha * direction_unit_x
u_y = midpoint_y + alpha * direction_unit_y

# to move the area forward from the starting point of the receivers
forward_x = -direction_unit_y  # Rotate counterclockwise
forward_y = direction_unit_x

# Step 4: Normalize forward vector
norm = np.sqrt(forward_x**2 + forward_y**2)
forward_unit_x = forward_x / norm
forward_unit_y = forward_y / norm

# Step 5: Shift the area by 100 meters in the forward direction
shift_distancex = 0  # Distance to move the area
shift_distancey = 0  # Distance to move the area

shift_x = shift_distancex * forward_unit_x
shift_y = shift_distancey * forward_unit_y

# New shifted center
u_shifted_x = midpoint_x + shift_x
u_shifted_y = midpoint_y + shift_y

# Output the calculated u
print(f"u_x: {u_shifted_x}, u_y: {u_shifted_y}")

###****

u3=np.array([[130],[-130]]) # dronedata2 130/10 gia na ine extos o stoxos
u3=np.array([[u_shifted_x],[u_shifted_x]]) # dronedata2 130/10 gia na ine extos o stoxos

#u3=np.array([[482],[-30]]) # dronedataTF ***


u4=np.array([[200],[-220]])
u4=np.array([[250],[-250]])

u4=np.array([[195],[-500]])

u4=np.array([[300],[-300]])


u4=np.array([[355],[-400]])

u4=np.array([[70],[-70]])


u1=np.array([[80],[-80]])

u2=np.array([[80],[-100]])

''''#***********
my_data = genfromtxt('./phd_filter_particles_phd_ground_truth/data_radar_real_experiments/predictions_AI3.csv', delimiter=',')
AI_data=my_data.T
zradar_measurements[0,0:27]=AI_data[1,0:27]
zradar_measurements[1,0:27]=AI_data[0,0:27]
zradar_measurements[2,0:27]=AI_data[3,0:27]
zradar_measurements[3,0:27]=AI_data[2,0:27]
#*************'''

if nAgents == 1:
    #zradar_measurements = zradar_measurements[:,0:4] # at least 4 for real time we need to get 4 values from the txt's and then the next 4
    # print("FAE SKATA")
    # print(zradar_measurements)
    a = Phd_Filter(model, truth, u3,
                   tx.x, tx.y,
                   rx1.x, rx1.y,
                   rx2.x, rx2.y,
                   radar.mlambda,
                   Radar_truth,    #for real data add the following zradar_measurements and call previously the load_doa_txt and build_rfd_theta_Zlist functions to build the list

                   zradar_measurements=zradar_measurements,  # <— force simulation path +++ we have to include real data here add isradar="radar_rfd_rx2range_real"
                   target_radar_gt=target_radar_gt,
                   isradar=phd_mode,
                   J_max=_phd_params['J_max'],
                   J_target=_phd_params['J_target'])
    agents = [a]
    # print(f"Zradar measurments: {zradar_measurements}")

elif nAgents == 2:
    a1 = Phd_Filter(model, truth, u3, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth2,
                    zradar_measurements2, target_radar_gt2, isradar=phd_mode)

    a2 = Phd_Filter(model, truth, u1, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth,
                    zradar_measurements, target_radar_gt, isradar=phd_mode)
    agents = [a1, a2]
elif nAgents == 3:
    a1 = Phd_Filter(model, truth, u3, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth2,
                    zradar_measurements2, target_radar_gt2, isradar=phd_mode)
    a2 = Phd_Filter(model, truth, u1, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth,
                    zradar_measurements, target_radar_gt, isradar=phd_mode)
    a3 = Phd_Filter(model, truth, u2, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth3,
                    zradar_measurements3, target_radar_gt3, isradar=phd_mode)
    agents = [a1, a2, a3]
else:
    a1 = Phd_Filter(model, truth, u3, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth2,
                    zradar_measurements2, target_radar_gt2, isradar=phd_mode)
    a2 = Phd_Filter(model, truth, u1, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth,
                    zradar_measurements, target_radar_gt, isradar=phd_mode)
    a3 = Phd_Filter(model, truth, u2, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth3,
                    zradar_measurements3, target_radar_gt3, isradar=phd_mode)

    a4 = Phd_Filter(model, truth, u4, tx.x, tx.y, rx1.x, rx1.y, rx2.x, rx2.y, radar.mlambda, Radar_truth4,
                    zradar_measurements4, target_radar_gt4, isradar=phd_mode)
    agents = [a1, a2, a3, a4]

'''a1 = Phd_Filter(model, truth, u4,tx.x,tx.y,rx1.x,rx1.y,rx2.x,rx2.y,radar.mlambda,Radar_truth,zradar_measurements,target_radar_gt,isradar="radar")

# uncomment to see tracking of multiple targets
a1 = Phd_Filter(model, truth, u3,tx.x,tx.y,rx1.x,rx1.y,rx2.x,rx2.y,radar.mlambda,Radar_truth2,zradar_measurements2,target_radar_gt2,isradar="radar")

a2 = Phd_Filter(model, truth, u1,tx.x,tx.y,rx1.x,rx1.y,rx2.x,rx2.y,radar.mlambda,Radar_truth,zradar_measurements,target_radar_gt,isradar="radar")
#a2 = Phd_Filter(model, truth, u3,tx.x,tx.y,rx1.x,rx1.y,rx2.x,rx2.y,radar.mlambda,Radar_truth2,zradar_measurements2,target_radar_gt2,isradar="radar")


a3 = Phd_Filter(model, truth, u2,tx.x,tx.y,rx1.x,rx1.y,rx2.x,rx2.y,radar.mlambda,Radar_truth,zradar_measurements,target_radar_gt,isradar="notradar")
a3 = Phd_Filter(model, truth, u2,tx.x,tx.y,rx1.x,rx1.y,rx2.x,rx2.y,radar.mlambda,Radar_truth3,zradar_measurements3,target_radar_gt3,isradar="radar")

agents = [a1, a2, a3]'''



# Set up interactive plotting
import matplotlib.pyplot as plt
plt.ion()
figId = 2
fig = plt.figure(figId)

# Explicitly show the figure window and test if it's working
try:
    plt.show(block=False)
    print(f"Plot window created with backend: {plt.get_backend()}")
    print("If you don't see a plot window, there might be a backend issue")
except Exception as e:
    print(f"Warning: Could not display plot window: {e}")
    
# print("the number of measurement points:", zradar_measurements.shape[1])

# Automatically set loop range based on available measurements
if real_data_flag==1:
    numberofradar_samples = len(zradar_measurements)
    print(f"[INFO] Will process {numberofradar_samples} radar measurement steps")
else:
    numberofradar_samples = 60  # Default for simulated data

lat_lon_target_drone_list=[]
lat_lon_target_drone_list_gt=[]

# Initialize list for calculated measurements (range, doppler, distance)
calculated_measurements_data = []

# Import shutdown check function
from f_util_RF import is_shutdown_requested

for k in range(1, numberofradar_samples):
    # Check for shutdown request at the beginning of each iteration
    if is_shutdown_requested():
        print(f"Shutdown requested - stopping simulation at step {k}")
        break
        
    count=0
    #test = zradar_measurements[:,k]  # kkkkk  get the current measuremetnt (1)
    # real time block
    ###

    for j in range(len(agents)):
        print("agent id:", j)
        #agents[j].zradar_measurements = test # kkkkk (1)
        #print("to test", test) #kkkk (1) another (1) in phd_filter.py
        agents[j].run(k)
        # agents[j].run(k,1)
        count = count + np.floor(np.sum(agents[j].w_update))
        if j == len(agents)-1:
            print("estimated targets", count)
    #agents[0].run(k) #previous example with one target
    #agents[1].run(k) #previous example with one target

    ## from meters to decimal degrees


    '''try:
        latitude_drone,longitude_drone=generate_lat_lon(agents[j].Xmat[k][0][0],agents[j].Xmat[k][2][0],rx1.x,rx1.y)
        lat_lon_target_drone_list.append([latitude_drone, longitude_drone])
        latitude_dronegt,longitude_drone_gt=generate_lat_lon(target_radar_gt[0][k],target_radar_gt[1][k],rx1.x,rx1.y)
        lat_lon_target_drone_list_gt.append([latitude_dronegt, longitude_drone_gt])
        mdic = {"PHDFILTER_estimation_exp": lat_lon_target_drone_list, "label": "experimentPHDFILTER3"}
        savemat("PHDFILTER_estimation_linear.mat", mdic)
        mdic = {"PHDFILTER_GT3": lat_lon_target_drone_list_gt, "label": "experimentPHDFILTERGT3"}
        savemat("PHDFILTER_ground_truth2_linear.mat", mdic)
        # Proceed with the rest of the code that uses x_est
    except IndexError:
        # Handle the case when the list or array is empty or k is out of bounds
        # For example, provide a default value or skip the operation
        x_est = None  # Default value or handle accordingly
        print("Warning: Xmat is empty or k is out of bounds")'''

    for j in range(len(agents)):
        try:
            latitude_drone, longitude_drone = generate_lat_lon(agents[j].Xmat[k][0][0], agents[j].Xmat[k][2][0], rx1.x, rx1.y,j)
            lat_lon_target_drone_list.append([latitude_drone, longitude_drone])
            
            # Send location to server (non-blocking - continue on failure)
            # success, error = postSaveDroneLocation({"latitude": latitude_drone, "longitude": longitude_drone})
            # if not success and k % 10 == 0:  # Only print errors occasionally to avoid spam
            #     print(f"  [Note] Could not send location to server: {error}")

        except IndexError:
            print(f"Warning: Xmat for agent {j} is empty or k is out of bounds")
            #lat_lon_target_drone_list.append([None, None])  # Default value or handle accordingly

            # Compute ground truth lat/lon (if applicable, assuming target_radar_gt is same for all agents)
        try:
            if j == 0:
                latitude_dronegt, longitude_drone_gt = generate_lat_lon2(target_radar_gt[0][k],
                                                                             target_radar_gt[1][k], rx1.x, rx1.y, j)
                lat_lon_target_drone_list_gt.append([latitude_dronegt, longitude_drone_gt])
            elif j == 1:
                latitude_dronegt, longitude_drone_gt = generate_lat_lon2(target_radar_gt2[0][k],
                                                                             target_radar_gt2[1][k], rx1.x, rx1.y, j)
                lat_lon_target_drone_list_gt.append([latitude_dronegt, longitude_drone_gt])
            else:
                    print("Warning more agents than two")
        except IndexError:
                print("Warning: target_radar_gt is empty or k is out of bounds")
                lat_lon_target_drone_list_gt.append([None, None])  # Default value or handle accordingly

    # Capture CALCULATED values for CSV (range, doppler, distance from camera)
    try:
        if k < len(target_radar_gt[0]):
            # Get CALCULATED range and doppler (from simulation)
            range_calculated = r1[k-1] if k-1 < len(r1) else 0
            doppler_calculated = fd1[k-1] if k-1 < len(fd1) else 0
            
            # Calculate distance from RX2 (camera) to target based on ground truth
            gt_x = target_radar_gt[0][k]
            gt_y = target_radar_gt[1][k]
            
            # RX2 position relative to RX1
            rx2_relative_x = rx2.x - rx1.x
            rx2_relative_y = rx2.y - rx1.y
            
            # Target position relative to RX2
            target_x_from_rx2 = gt_x - rx2_relative_x
            target_y_from_rx2 = gt_y - rx2_relative_y
            
            # CALCULATED distance from RX2 (camera) to target
            distance_calculated = calculate_euclidean_distance(0, 0, target_x_from_rx2, target_y_from_rx2)
            
            # Store calculated data
            calculated_measurements_data.append({
                'sample_id': k,
                'range_calculated_m': range_calculated,
                'doppler_calculated_hz': doppler_calculated,
                'distance_from_camera_calculated_m': distance_calculated
            })
            
            # Debug print every 10 samples
            if k % 10 == 0:
                print(f"  [CSV] Captured data at k={k}: range={range_calculated:.2f}m, doppler={doppler_calculated:.2f}Hz, dist={distance_calculated:.2f}m")
    except Exception as e:
        print(f"Warning: Could not capture calculated data at k={k}: {e}")


    # Save results
    #mdic_est = {"PHDFILTER_estimation_exp": lat_lon_target_drone_list, "label": "experimentPHDFILTER3"}
    #savemat("PHDFILTER_estimation_linear.mat", mdic_est)
    #mdic_gt = {"PHDFILTER_GT3": lat_lon_target_drone_list_gt, "label": "experimentPHDFILTERGT3"}
    #savemat("PHDFILTER_ground_truth2_linear.mat", mdic_gt)



    # Periodic saving every 50 iterations to preserve data in case of interruption
    if k % 50 == 0 and len(lat_lon_target_drone_list) > 0:
        try:
            # Save to txt file periodically
            output_path = get_output_path('drone_estimates_lat_lon.txt')
            with open(output_path, 'w') as f:
                f.write("latitude,longitude\n")  # Header
                for lat, lon in lat_lon_target_drone_list:
                    if lat is not None and lon is not None:
                        f.write(f"{lat:.8f},{lon:.8f}\n")
            print(f"✓ Periodic save: {len(lat_lon_target_drone_list)} estimates saved to {output_path} (k={k})")
            
            # Save calculated measurements CSV periodically
            if len(calculated_measurements_data) > 0:
                import pandas as pd
                df_calc = pd.DataFrame(calculated_measurements_data)
                output_csv_path = get_output_path('range_doppler_distances_simulated.csv')
                df_calc.to_csv(output_csv_path, index=False)
                print(f"✓ Periodic save: {len(calculated_measurements_data)} calculated values saved to CSV (k={k})")
        except Exception as e:
            print(f"Warning: Failed to save periodic data: {e}")

    # to plot the decimal degrees
    '''if k==20:
        lats, lons = zip(*lat_lon_target_drone_list)

        # Create scatter plot
        plt.figure(figsize=(8, 6))
        plt.scatter(lons, lats, color='blue', marker='o')
        plt.title('Scatter Plot of Points with Latitude and Longitude')
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.grid(True)
        plt.pause(2)
        plt.close(figId)'''


        ## from meters to decimal degrees

    # Call plotting function and check its return value
    plot_success = f_util_rf.livePlot_radar(model, truth, agents, k, figId, Radar_truth, tx, rx1, rx2)
    
    # If plotting function returned False, it means shutdown was requested
    if plot_success is False:
        print(f"Plotting function requested shutdown at step {k}")
        break
    
    # Additional shutdown check after plotting
    if is_shutdown_requested():
        print(f"Shutdown requested - stopping simulation after step {k}")
        break
        
#prosoxi sto f_util gia to R kai to clutter tou radar , prepi na allaxtoun // an den exw kales arxikes sinthikes den to vriski

# Simulation completed - clean up
print("Simulation completed successfully!")
print(f"Total calculated measurements captured: {len(calculated_measurements_data)}")
from f_util_RF import cleanup_matplotlib
cleanup_matplotlib()

# Save results to .mat files (same as signal_handler)
print('Saving results to mat files...')
if 'lat_lon_target_drone_list' in globals() and lat_lon_target_drone_list is not None:
    try:
        mdic_est = {"PHDFILTER_estimation_exp": lat_lon_target_drone_list, "label": "experimentPHDFILTER3"}
        output_path = get_output_path("PHDFILTER_estimation_linear.mat")
        savemat(output_path, mdic_est)
        print(f"✓ Saved estimation data ({len(lat_lon_target_drone_list)} estimates) to {output_path}")
    except Exception as e:
        print(f"Error saving estimation data: {e}")
else:
    print("Warning: Estimation data is not defined or is None. Skipping save.")

if 'lat_lon_target_drone_list_gt' in globals() and lat_lon_target_drone_list_gt is not None:
    try:
        mdic_gt = {"PHDFILTER_GT3": lat_lon_target_drone_list_gt, "label": "experimentPHDFILTERGT3"}
        output_path = get_output_path("PHDFILTER_ground_truth2_linear.mat")
        savemat(output_path, mdic_gt)
        print(f"✓ Saved ground truth data ({len(lat_lon_target_drone_list_gt)} points) to {output_path}")
    except Exception as e:
        print(f"Error saving ground truth data: {e}")
else:
    print("Warning: Ground truth data is not defined or is None. Skipping save.")

# Save estimated lat/lon to txt file
print('Saving estimated positions to txt file...')
if 'lat_lon_target_drone_list' in globals() and lat_lon_target_drone_list is not None:
    try:
        output_path = get_output_path('drone_estimates_lat_lon.txt')
        with open(output_path, 'w') as f:
            f.write("latitude,longitude\n")  # Header
            for lat, lon in lat_lon_target_drone_list:
                if lat is not None and lon is not None:
                    f.write(f"{lat:.8f},{lon:.8f}\n")
        print(f"✓ Saved estimation data to {output_path} ({len(lat_lon_target_drone_list)} estimates)")
    except Exception as e:
        print(f"Error saving txt estimation data: {e}")
else:
    print("Warning: Estimation data is not defined or is None. Skipping txt save.")

# Save final calculated measurements CSV
print('Saving calculated measurements to CSV file...')
if 'calculated_measurements_data' in globals() and len(calculated_measurements_data) > 0:
    try:
        import pandas as pd
        df_calc = pd.DataFrame(calculated_measurements_data)
        output_csv_path = get_output_path('range_doppler_distances_simulated.csv')
        df_calc.to_csv(output_csv_path, index=False)
        print(f"✓ Saved {len(calculated_measurements_data)} calculated measurements to {output_csv_path}")
        
        # Print summary
        print("\n=== Calculated Measurements Summary ===")
        print(f"Range (calculated): {df_calc['range_calculated_m'].mean():.2f}m avg, {df_calc['range_calculated_m'].std():.2f}m std")
        print(f"Doppler (calculated): {df_calc['doppler_calculated_hz'].mean():.2f}Hz avg, {df_calc['doppler_calculated_hz'].std():.2f}Hz std")
        print(f"Distance from camera (calculated): {df_calc['distance_from_camera_calculated_m'].mean():.2f}m avg, {df_calc['distance_from_camera_calculated_m'].std():.2f}m std")
    except Exception as e:
        print(f"Error saving calculated measurements CSV: {e}")
else:
    print("Warning: No calculated measurement data to save.")

print('Results saved successfully.')

# Create trajectory comparison plot
print('Creating trajectory comparison plot...')
if 'lat_lon_target_drone_list' in globals() and lat_lon_target_drone_list is not None and \
   'lat_lon_target_drone_list_gt' in globals() and lat_lon_target_drone_list_gt is not None:

    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12, 8))

        # Extract and convert estimated trajectory to meters (filter out None values)
        est_xs = []
        est_ys = []
        for lat, lon in lat_lon_target_drone_list:
            if lat is not None and lon is not None:
                x, y = lat_lon_to_cartesian(lat, lon)
                est_xs.append(x)
                est_ys.append(y)

        # Extract and convert ground truth trajectory to meters (filter out None values)
        gt_xs = []
        gt_ys = []
        for lat, lon in lat_lon_target_drone_list_gt:
            if lat is not None and lon is not None:
                x, y = lat_lon_to_cartesian(lat, lon)
                gt_xs.append(x)
                gt_ys.append(y)

        if len(est_xs) > 0 and len(gt_xs) > 0:
            # Plot ground truth trajectory in meters
            plt.plot(gt_xs, gt_ys, 'b-', linewidth=2, marker='o', markersize=3,
                    label='Ground Truth Trajectory', alpha=0.8)

            # Plot estimated trajectory in meters
            plt.plot(est_xs, est_ys, 'r--', linewidth=2, marker='s', markersize=3,
                    label='Estimated Trajectory', alpha=0.8)

            plt.xlabel('X Position (meters)', fontsize=12)
            plt.ylabel('Y Position (meters)', fontsize=12)
            plt.title('Real vs Estimated Drone Trajectory Comparison (Meters)', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.legend(loc='upper right', fontsize=10)
            plt.axis('equal')  # Equal aspect ratio

            plt.tight_layout()

            # Save the plot
            output_path = get_output_path('trajectory_comparison.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f'✓ Saved trajectory comparison plot to {output_path}')

            # Try to show the plot (may not work in headless environments)
            try:
                plt.show(block=False)
                print('✓ Trajectory comparison plot displayed')
            except:
                print('Note: Could not display plot (may be in headless environment)')

            plt.close()

        else:
            print('Warning: No valid trajectory data found for plotting')

    except Exception as e:
        print(f'Error creating trajectory comparison plot: {e}')
else:
    print('Warning: Missing trajectory data for comparison plot')

'''
# Commented out old interactive plotting code
plt.ion()
figId = 3
plt.figure(figId)
plt.show()

# Run simulation for k in range(1, truth.K+1):
for k in range(1, numberofradar_samples):

    for j in range(nAgents):
        agents[j].run(k)

    f_util.livePlot(model, truth, agents, k, figId,Radar_truth)'''
