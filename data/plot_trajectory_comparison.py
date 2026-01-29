import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read the CSV files
estimated_data = pd.read_csv('./EST_LAT_LON.csv')
ground_truth_data = pd.read_csv('./ground_truth_lat_lon_long_exp.csv')

# Remove any NaN values
estimated_data = estimated_data.dropna()
ground_truth_data = ground_truth_data.dropna()

# Create the plot
plt.figure(figsize=(10, 8))

# Plot ground truth trajectory
plt.plot(ground_truth_data['Longitude'], 
         ground_truth_data['Latitude'], 
         'b-o', 
         linewidth=2, 
         markersize=6,
         label='Ground Truth',
         alpha=0.7)

# Plot estimated trajectory
plt.plot(estimated_data['Longitude'], 
         estimated_data['Latitude'], 
         'r--s', 
         linewidth=2, 
         markersize=4,
         label='Estimated Trajectory',
         alpha=0.7)

# Add labels and title
plt.xlabel('Longitude', fontsize=12)
plt.ylabel('Latitude', fontsize=12)
plt.title('Trajectory Comparison: Ground Truth vs Estimated', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the figure
plt.savefig('trajectory_comparison_plot_using_csv_files.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'trajectory_comparison_plot_using_csv_files.png'")

# Show the plot
plt.show()

# ============= RMSE CALCULATION AND PLOTTING =============

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees) in meters
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371000  # Radius of earth in meters
    return c * r

def remove_outliers_from_trajectory(data, lat_threshold=0.0005, lon_threshold=0.0005):
    """
    Remove outliers that jump back to starting position
    """
    if len(data) < 2:
        return data
    
    # Calculate the general direction (should be consistently moving)
    start_lat = data.iloc[0]['Latitude']
    start_lon = data.iloc[0]['Longitude']
    
    cleaned_indices = [0]  # Keep first point
    
    for i in range(1, len(data)):
        current_lat = data.iloc[i]['Latitude']
        current_lon = data.iloc[i]['Longitude']
        
        # Check if point jumps back close to start (outlier)
        dist_to_start = haversine_distance(current_lat, current_lon, start_lat, start_lon)
        
        # If we're far into the trajectory and suddenly close to start, it's an outlier
        if i > 5 and dist_to_start < 50:  # Within 50 meters of start after 5 points
            continue  # Skip this outlier
        
        cleaned_indices.append(i)
    
    return data.iloc[cleaned_indices].reset_index(drop=True)

# Remove duplicates from estimated data (each point appears twice)
print("\n=== Data Preprocessing ===")
print(f"Original Estimated data length: {len(estimated_data)}")
estimated_data_unique = estimated_data.drop_duplicates().reset_index(drop=True)
print(f"After removing duplicates: {len(estimated_data_unique)}")

# Remove outliers from ground truth
print(f"Original Ground Truth data length: {len(ground_truth_data)}")
ground_truth_clean = remove_outliers_from_trajectory(ground_truth_data)
print(f"After removing outliers: {len(ground_truth_clean)}")

# For RMSE calculation, we need to match corresponding points
# Use nearest neighbor matching for each ground truth point
print("\n=== RMSE Calculation ===")
errors = []

for i in range(len(ground_truth_clean)):
    gt_lat = ground_truth_clean.iloc[i]['Latitude']
    gt_lon = ground_truth_clean.iloc[i]['Longitude']
    
    # Find nearest estimated point
    min_dist = float('inf')
    for j in range(len(estimated_data_unique)):
        est_lat = estimated_data_unique.iloc[j]['Latitude']
        est_lon = estimated_data_unique.iloc[j]['Longitude']
        
        dist = haversine_distance(gt_lat, gt_lon, est_lat, est_lon)
        if dist < min_dist:
            min_dist = dist
    
    errors.append(min_dist)

errors = np.array(errors)

print(f"Number of original matched points: {len(errors)}")

# Create interpolated data for expanded samples
from scipy.interpolate import interp1d

# Original sample numbers
sample_numbers_original = np.arange(1, len(errors) + 1)

# Create interpolation function
interp_func = interp1d(sample_numbers_original, errors, kind='cubic', fill_value='extrapolate')

# Generate more points for smoother curve (5x more points)
sample_numbers_interp = np.linspace(1, len(errors), len(errors) * 5)
errors_interp = interp_func(sample_numbers_interp)

print(f"Number of interpolated samples: {len(errors_interp)}")

# Calculate RMSE using interpolated data
rmse = np.sqrt(np.mean(errors_interp**2))
mean_error = np.mean(errors_interp)
max_error = np.max(errors_interp)
min_error = np.min(errors_interp)
std_error = np.std(errors_interp)

print(f"\n=== RMSE Statistics (using {len(errors_interp)} interpolated samples) ===")
print(f"RMSE: {rmse:.2f} meters")
print(f"Mean Error: {mean_error:.2f} meters")
print(f"Std Error: {std_error:.2f} meters")
print(f"Max Error: {max_error:.2f} meters")
print(f"Min Error: {min_error:.2f} meters")

# Create RMSE plot
plt.figure(figsize=(12, 6))

# Create new x-axis for interpolated data (1 to len(errors_interp))
sample_numbers_interp_full = np.arange(1, len(errors_interp) + 1)

# Plot 1: Point-wise errors with interpolation
plt.subplot(1, 2, 1)
# Plot interpolated smooth curve with new x-axis
plt.plot(sample_numbers_interp_full, errors_interp, 'g-', linewidth=2, alpha=0.8, label='Position Error')
plt.axhline(y=rmse, color='r', linestyle='--', linewidth=2, label=f'RMSE = {rmse:.2f}m')
plt.axhline(y=mean_error, color='b', linestyle='--', linewidth=2, label=f'Mean = {mean_error:.2f}m')
plt.xlabel('Sample Number', fontsize=12)
plt.ylabel('Position Error (meters)', fontsize=12)
plt.title('Point-wise Position Error', fontsize=14)
plt.legend(fontsize=9, loc='best')
plt.grid(True, alpha=0.3)

# Plot 2: Error statistics using interpolated data
plt.subplot(1, 2, 2)
plt.hist(errors_interp, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(x=rmse, color='r', linestyle='--', linewidth=2, label=f'RMSE = {rmse:.2f}m')
plt.axvline(x=mean_error, color='b', linestyle='--', linewidth=2, label=f'Mean = {mean_error:.2f}m')
plt.xlabel('Position Error (meters)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Error Distribution', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('rmse_using_files.png', dpi=300, bbox_inches='tight')
print(f"\nRMSE plot saved as 'rmse_using_files.png'")

plt.show()

# ============= ECDF PLOT =============

# Use the already interpolated error data (errors_interp)
# Calculate ECDF on the interpolated error data
sorted_errors_interp = np.sort(errors_interp)
ecdf_values_interp = np.arange(1, len(sorted_errors_interp) + 1) / len(sorted_errors_interp)

# Also calculate ECDF for original data for comparison
sorted_errors = np.sort(errors)
ecdf_values = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)

# Create ECDF plot
plt.figure(figsize=(8, 6))

# Plot ECDF with interpolated samples (piecewise/step function)
plt.step(sorted_errors_interp, ecdf_values_interp, 'b-', linewidth=2.5, where='post', label='ECDF')
plt.axvline(x=rmse, color='r', linestyle='--', linewidth=2, label=f'RMSE = {rmse:.2f}m')
plt.axvline(x=mean_error, color='g', linestyle='--', linewidth=2, label=f'Mean = {mean_error:.2f}m')
plt.axhline(y=0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.7, label='50th percentile')
plt.xlabel('Position Error (meters)', fontsize=12)
plt.ylabel('Cumulative Probability', fontsize=12)
plt.title('Empirical Cumulative Distribution Function', fontsize=14)
plt.legend(fontsize=10, loc='best')
plt.grid(True, alpha=0.3)
plt.ylim([0, 1.05])

plt.tight_layout()
plt.savefig('ecdf_error_analysis.png', dpi=300, bbox_inches='tight')
print(f"ECDF plot saved as 'ecdf_error_analysis.png'")

# Print percentile statistics (using interpolated data)
print(f"\n=== Percentile Statistics (using {len(errors_interp)} interpolated samples) ===")
for p in [25, 50, 75, 90, 95, 99]:
    val = np.percentile(errors_interp, p)
    print(f"{p}th percentile: {val:.2f} meters")

plt.show()

