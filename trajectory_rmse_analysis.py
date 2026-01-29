#!/usr/bin/env python3
"""
Trajectory RMSE Analysis Tool

This script loads the PHD filter estimation results and ground truth data from .mat files,
computes RMSE (Root Mean Square Error) between estimated and ground truth trajectories
for points 27-45, and generates an interpolated point-by-point RMSE error plot.

Usage:
    python trajectory_rmse_analysis.py

Input files:
    - PHDFILTER_estimation_linear.mat: Contains estimated drone positions
    - PHDFILTER_ground_truth2_linear.mat: Contains ground truth drone positions

Analysis Range:
    - Analyzes trajectory points from index 27 to 45 (inclusive)
    - 5x cubic interpolation to increase data points for better RMSE analysis
    - Point-by-point RMSE error visualization with interpolation
    - RMSE computed over the interpolated trajectory points

Features:
    - Data interpolation: 5x increase in trajectory points using cubic splines
    - Interpolated error curve for smoother visualization (10x more points)
    - Original data points marked as circles
    - X-axis: Sample Number (0 to number of interpolated samples)
    - Clean legend with only Data Points and RMSE line

Output:
    - trajectory_rmse_analysis.png: Interpolated point-by-point RMSE plot
    - Console output with RMSE statistics for points 27-45
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from pathlib import Path
import math

def lat_lon_to_cartesian(lat, lon):
    """Convert latitude/longitude to Cartesian coordinates in meters"""
    R = 6371000  # Earth radius in meters
    x = R * math.radians(lon)
    y = R * math.log(math.tan(math.pi/4 + math.radians(lat)/2))
    return x, y

def cartesian_to_lat_lon(x, y):
    """Convert Cartesian coordinates back to latitude/longitude"""
    R = 6371000  # Earth radius in meters
    lon = math.degrees(x / R)
    lat = math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)
    return lat, lon

def load_trajectory_data(mat_file_path):
    """
    Load trajectory data from .mat file

    Args:
        mat_file_path: Path to .mat file

    Returns:
        numpy array: Trajectory data (N, 2) where columns are [lat, lon]
    """
    if not Path(mat_file_path).exists():
        raise FileNotFoundError(f"File not found: {mat_file_path}")

    # Load .mat file
    mat_data = sio.loadmat(mat_file_path)

    # Extract the main data array (skip metadata keys that start with '__')
    data_keys = [key for key in mat_data.keys() if not key.startswith('__')]

    if len(data_keys) == 0:
        raise ValueError(f"No data found in {mat_file_path}")

    # Get the main data array
    trajectory_data = mat_data[data_keys[0]]  # Should be shape (N, 2)

    if trajectory_data.shape[1] != 2:
        raise ValueError(f"Expected data shape (N, 2), got {trajectory_data.shape}")

    return trajectory_data

def compute_rmse(estimated_traj, ground_truth_traj, convert_to_meters=True, start_idx=27, end_idx=45):
    """
    Compute RMSE between estimated and ground truth trajectories for points 27-45

    Args:
        estimated_traj: Estimated trajectory (N, 2) [lat, lon]
        ground_truth_traj: Ground truth trajectory (M, 2) [lat, lon]
        convert_to_meters: Whether to compute RMSE in meters (True) or degrees (False)
        start_idx: Start index for analysis (default 27)
        end_idx: End index for analysis (default 45)

    Returns:
        dict: RMSE statistics and aligned trajectories
    """
    # Use points from start_idx to end_idx
    est_subset = estimated_traj[start_idx:end_idx+1]  # +1 to include end_idx
    gt_subset = ground_truth_traj[start_idx:end_idx+1]

    # Ensure we have enough points
    if len(est_subset) == 0 or len(gt_subset) == 0:
        raise ValueError(f"Not enough data points in range {start_idx}:{end_idx}. "
                        f"Estimated: {len(est_subset)} points, Ground truth: {len(gt_subset)} points")

    # Interpolate to increase number of points (5x interpolation)
    interpolation_factor = 5
    original_length = min(len(est_subset), len(gt_subset))

    if original_length > 1:
        # Create interpolation indices
        original_indices = np.arange(original_length)
        interpolated_indices = np.linspace(0, original_length-1, original_length * interpolation_factor)

        # Interpolate latitude and longitude separately for both trajectories
        from scipy import interpolate

        # Estimated trajectory interpolation
        est_lat_interp = interpolate.interp1d(original_indices, est_subset[:original_length, 0], kind='cubic' if original_length > 3 else 'linear')
        est_lon_interp = interpolate.interp1d(original_indices, est_subset[:original_length, 1], kind='cubic' if original_length > 3 else 'linear')

        # Ground truth trajectory interpolation
        gt_lat_interp = interpolate.interp1d(original_indices, gt_subset[:original_length, 0], kind='cubic' if original_length > 3 else 'linear')
        gt_lon_interp = interpolate.interp1d(original_indices, gt_subset[:original_length, 1], kind='cubic' if original_length > 3 else 'linear')

        # Generate interpolated trajectories
        est_trunc = np.column_stack((
            est_lat_interp(interpolated_indices),
            est_lon_interp(interpolated_indices)
        ))

        gt_trunc = np.column_stack((
            gt_lat_interp(interpolated_indices),
            gt_lon_interp(interpolated_indices)
        ))
    else:
        # If only one point, use it as-is
        est_trunc = est_subset[:original_length]
        gt_trunc = gt_subset[:original_length]

    if convert_to_meters:
        # Convert to Cartesian coordinates for meter-based RMSE
        est_cartesian = np.array([lat_lon_to_cartesian(lat, lon) for lat, lon in est_trunc])
        gt_cartesian = np.array([lat_lon_to_cartesian(lat, lon) for lat, lon in gt_trunc])

        # Compute errors in meters
        errors = est_cartesian - gt_cartesian
        distances = np.sqrt(np.sum(errors**2, axis=1))  # Euclidean distance in meters
    else:
        # Compute errors in degrees
        errors = est_trunc - gt_trunc
        distances = np.sqrt(np.sum(errors**2, axis=1))  # Euclidean distance in degrees

    # Compute RMSE
    rmse = np.sqrt(np.mean(distances**2))

    # Additional statistics
    mean_error = np.mean(distances)
    std_error = np.std(distances)
    max_error = np.max(distances)
    min_error = np.min(distances)

    # Create interpolated sample indices for the interpolated data points
    if original_length > 1:
        sample_indices = np.linspace(start_idx, end_idx, len(distances))
    else:
        sample_indices = np.array([start_idx])

    return {
        'rmse': rmse,
        'mean_error': mean_error,
        'std_error': std_error,
        'max_error': max_error,
        'min_error': min_error,
        'errors': distances,
        'aligned_est': est_trunc,
        'aligned_gt': gt_trunc,
        'units': 'meters' if convert_to_meters else 'degrees',
        'indices': sample_indices,  # Interpolated sample indices
        'original_points': original_length,  # Keep track of original point count
        'interpolated_points': len(distances)  # Total interpolated points
    }

def plot_trajectory_comparison(est_traj, gt_traj, rmse_stats):
    """
    Create interpolated point-by-point RMSE error plot with sample numbers

    Args:
        est_traj: Estimated trajectory (N, 2) [lat, lon]
        gt_traj: Ground truth trajectory (N, 2) [lat, lon]
        rmse_stats: RMSE statistics from compute_rmse()
    """
    fig = plt.figure(figsize=(12, 8))

    # Original data points
    indices = rmse_stats['indices']
    errors = rmse_stats['errors']

    # Create interpolated points for smoother visualization
    # Use 10x more points for smoother curve
    num_interpolation_points = len(errors) * 10
    # Create sample numbers from 0 to number of interpolated samples for x-axis
    sample_numbers = np.linspace(0, len(errors)-1, num_interpolation_points)

    # For interpolation, we need to map the original indices to 0-based sample numbers
    sample_indices_for_interp = np.linspace(0, len(errors)-1, len(errors))

    # Interpolate error values using cubic spline for smoothness
    from scipy import interpolate
    if len(errors) > 3:  # Need at least 4 points for cubic interpolation
        interp_func = interpolate.interp1d(sample_indices_for_interp, errors, kind='cubic')
        interpolated_errors = interp_func(sample_numbers)
    else:
        # Fall back to linear interpolation if not enough points
        interp_func = interpolate.interp1d(sample_indices_for_interp, errors, kind='linear')
        interpolated_errors = interp_func(sample_numbers)

    # Plot interpolated curve (no label in legend)
    plt.plot(sample_numbers, interpolated_errors, 'g-', linewidth=2, alpha=0.8)

    # Plot original data points as markers (use 0-based sample numbers)
    plt.plot(sample_indices_for_interp, errors, 'go', markersize=8, alpha=0.9,
             label='Data Points', markerfacecolor='white', markeredgewidth=2)

    # RMSE reference line
    plt.axhline(y=rmse_stats['rmse'], color='r', linestyle='--', linewidth=3,
                label=f'RMSE: {rmse_stats["rmse"]:.2f} {rmse_stats["units"]}')

    # Change x-axis to start from 0 to number of interpolated samples
    plt.xlabel('Sample Number', fontsize=14)
    plt.ylabel(f'Error ({rmse_stats["units"]})', fontsize=14)
    # Remove title
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    # Add statistics annotation
    stats_text = f"""RMSE: {rmse_stats['rmse']:.2f} {rmse_stats['units']}
Mean Error: {rmse_stats['mean_error']:.2f} {rmse_stats['units']}
Std Dev: {rmse_stats['std_error']:.2f} {rmse_stats['units']}
Max Error: {rmse_stats['max_error']:.2f} {rmse_stats['units']}
Min Error: {rmse_stats['min_error']:.2f} {rmse_stats['units']}"""

    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
             fontsize=11, verticalalignment='top', horizontalalignment='left',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

    plt.tight_layout()
    plt.savefig('trajectory_rmse_analysis.png', dpi=300, bbox_inches='tight')
    print('✓ Saved interpolated point-by-point RMSE plot to trajectory_rmse_analysis.png')

    # Try to show the plot
    try:
        plt.show(block=False)
        print('✓ Interpolated point-by-point RMSE plot displayed')
    except:
        print('Note: Could not display plot (may be in headless environment)')

    plt.close()

def main():
    """Main function to run the trajectory RMSE analysis"""

    print("🚁 Drone Trajectory RMSE Analysis")
    print("=" * 50)

    # File paths
    est_file = 'PHDFILTER_estimation_linear.mat'
    gt_file = 'PHDFILTER_ground_truth2_linear.mat'

    try:
        # Load trajectory data
        print(f"Loading estimated trajectory from: {est_file}")
        est_data = load_trajectory_data(est_file)

        print(f"Loading ground truth trajectory from: {gt_file}")
        gt_data = load_trajectory_data(gt_file)

        print(f"Estimated trajectory: {est_data.shape[0]} points")
        print(f"Ground truth trajectory: {gt_data.shape[0]} points")
        print()

        # Compute RMSE for points 27-45
        print("Computing RMSE analysis for trajectory points 27-45...")
        rmse_stats = compute_rmse(est_data, gt_data, convert_to_meters=True, start_idx=27, end_idx=45)

        # Print results
        indices = rmse_stats['indices']
        print("📊 RMSE Analysis Results (Points 27-45):")
        print(f"RMSE: {rmse_stats['rmse']:.2f} {rmse_stats['units']}")
        print(f"Mean Error: {rmse_stats['mean_error']:.2f} {rmse_stats['units']}")
        print(f"Standard Deviation: {rmse_stats['std_error']:.2f} {rmse_stats['units']}")
        print(f"Maximum Error: {rmse_stats['max_error']:.2f} {rmse_stats['units']}")
        print(f"Minimum Error: {rmse_stats['min_error']:.2f} {rmse_stats['units']}")
        print(f"Trajectory points analyzed: {rmse_stats['interpolated_points']}")
        print()

        # Create plots
        print("Creating trajectory comparison plots...")
        plot_trajectory_comparison(rmse_stats['aligned_est'], rmse_stats['aligned_gt'], rmse_stats)

        print("\n✅ Analysis completed successfully!")
        print("Output files:")
        print("  - trajectory_rmse_analysis.png: Comprehensive analysis plot")

    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
