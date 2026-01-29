import pandas as pd
import folium
from folium import plugins
import numpy as np

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees) in meters
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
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
    
    start_lat = data.iloc[0]['Latitude']
    start_lon = data.iloc[0]['Longitude']
    
    cleaned_indices = [0]
    
    for i in range(1, len(data)):
        current_lat = data.iloc[i]['Latitude']
        current_lon = data.iloc[i]['Longitude']
        
        dist_to_start = haversine_distance(current_lat, current_lon, start_lat, start_lon)
        
        if i > 5 and dist_to_start < 50:
            continue
        
        cleaned_indices.append(i)
    
    return data.iloc[cleaned_indices].reset_index(drop=True)

# Read the CSV files
print("Reading data files...")
estimated_data = pd.read_csv('data/EST_LAT_LON.csv')
ground_truth_data = pd.read_csv('data/ground_truth_lat_lon_long_exp.csv')

# Remove any NaN values
estimated_data = estimated_data.dropna()
ground_truth_data = ground_truth_data.dropna()

# Remove duplicates from estimated data
estimated_data_unique = estimated_data.drop_duplicates().reset_index(drop=True)
print(f"Estimated data points: {len(estimated_data_unique)}")

# Remove outliers from ground truth
ground_truth_clean = remove_outliers_from_trajectory(ground_truth_data)
print(f"Ground truth data points: {len(ground_truth_clean)}")

# Calculate center point for map
all_lats = list(estimated_data_unique['Latitude']) + list(ground_truth_clean['Latitude'])
all_lons = list(estimated_data_unique['Longitude']) + list(ground_truth_clean['Longitude'])
center_lat = np.mean(all_lats)
center_lon = np.mean(all_lons)

print(f"Creating map centered at: {center_lat:.6f}, {center_lon:.6f}")

# Create map
m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=17,
    tiles='OpenStreetMap'
)

# Add satellite imagery option
folium.TileLayer('https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}',
                 attr='Google',
                 name='Google Satellite',
                 overlay=False,
                 control=True).add_to(m)

# Prepare ground truth trajectory
gt_coords = [[row['Latitude'], row['Longitude']] for _, row in ground_truth_clean.iterrows()]

# Prepare estimated trajectory
est_coords = [[row['Latitude'], row['Longitude']] for _, row in estimated_data_unique.iterrows()]

# Add ground truth trajectory
folium.PolyLine(
    gt_coords,
    color='blue',
    weight=4,
    opacity=0.8,
    popup='Ground Truth Trajectory',
    tooltip='Ground Truth'
).add_to(m)

# Add estimated trajectory
folium.PolyLine(
    est_coords,
    color='red',
    weight=3,
    opacity=0.7,
    popup='Estimated Trajectory',
    tooltip='Estimated Trajectory',
    dash_array='10'
).add_to(m)

# Custom UAV/Drone icon using SVG (quadcopter design)
uav_icon_html_blue = '''
<div>
    <svg width="32" height="32" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
        <g fill="blue" stroke="blue" stroke-width="1.5">
            <!-- Propeller circles -->
            <circle cx="8" cy="8" r="4" fill="none"/>
            <circle cx="24" cy="8" r="4" fill="none"/>
            <circle cx="8" cy="24" r="4" fill="none"/>
            <circle cx="24" cy="24" r="4" fill="none"/>
            <!-- Arms -->
            <line x1="12" y1="12" x2="8" y2="8" stroke-width="2"/>
            <line x1="20" y1="12" x2="24" y2="8" stroke-width="2"/>
            <line x1="12" y1="20" x2="8" y2="24" stroke-width="2"/>
            <line x1="20" y1="20" x2="24" y2="24" stroke-width="2"/>
            <!-- Center body -->
            <circle cx="16" cy="16" r="4" fill="blue"/>
        </g>
    </svg>
</div>
'''

uav_icon_html_red = '''
<div>
    <svg width="32" height="32" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg">
        <g fill="red" stroke="red" stroke-width="1.5">
            <!-- Propeller circles -->
            <circle cx="8" cy="8" r="4" fill="none"/>
            <circle cx="24" cy="8" r="4" fill="none"/>
            <circle cx="8" cy="24" r="4" fill="none"/>
            <circle cx="24" cy="24" r="4" fill="none"/>
            <!-- Arms -->
            <line x1="12" y1="12" x2="8" y2="8" stroke-width="2"/>
            <line x1="20" y1="12" x2="24" y2="8" stroke-width="2"/>
            <line x1="12" y1="20" x2="8" y2="24" stroke-width="2"/>
            <line x1="20" y1="20" x2="24" y2="24" stroke-width="2"/>
            <!-- Center body -->
            <circle cx="16" cy="16" r="4" fill="red"/>
        </g>
    </svg>
</div>
'''

# Add UAV icon for start point - Ground Truth
folium.Marker(
    gt_coords[0],
    popup=f'GT Start (UAV Launch)<br>Lat: {gt_coords[0][0]:.6f}<br>Lon: {gt_coords[0][1]:.6f}',
    tooltip='Ground Truth Start',
    icon=folium.DivIcon(html=uav_icon_html_blue)
).add_to(m)

# Add UAV icon for start point - Estimated
folium.Marker(
    est_coords[0],
    popup=f'Est Start (UAV Launch)<br>Lat: {est_coords[0][0]:.6f}<br>Lon: {est_coords[0][1]:.6f}',
    tooltip='Estimated Start',
    icon=folium.DivIcon(html=uav_icon_html_red)
).add_to(m)

# Add circle markers along the trajectories for better visibility
for i, coord in enumerate(gt_coords[::3]):  # Every 3rd point to avoid clutter
    folium.CircleMarker(
        coord,
        radius=3,
        color='darkblue',
        fill=True,
        fillColor='blue',
        fillOpacity=0.6,
        popup=f'GT Point {i*3}<br>Lat: {coord[0]:.6f}<br>Lon: {coord[1]:.6f}'
    ).add_to(m)

for i, coord in enumerate(est_coords[::3]):  # Every 3rd point
    folium.CircleMarker(
        coord,
        radius=2,
        color='darkred',
        fill=True,
        fillColor='red',
        fillOpacity=0.6,
        popup=f'Est Point {i*3}<br>Lat: {coord[0]:.6f}<br>Lon: {coord[1]:.6f}'
    ).add_to(m)

# Calculate RMSE for legend
errors = []
for i in range(len(ground_truth_clean)):
    gt_lat = ground_truth_clean.iloc[i]['Latitude']
    gt_lon = ground_truth_clean.iloc[i]['Longitude']
    
    min_dist = float('inf')
    for j in range(len(estimated_data_unique)):
        est_lat = estimated_data_unique.iloc[j]['Latitude']
        est_lon = estimated_data_unique.iloc[j]['Longitude']
        
        dist = haversine_distance(gt_lat, gt_lon, est_lat, est_lon)
        if dist < min_dist:
            min_dist = dist
    
    errors.append(min_dist)

rmse = np.sqrt(np.mean(np.array(errors)**2))

# Add legend
legend_html = f'''
<div style="position: fixed; 
     top: 10px; right: 10px; width: 280px; height: auto; 
     background-color: white; z-index:9999; font-size:14px;
     border:2px solid grey; border-radius: 5px; padding: 10px">
     <h4 style="margin-top:0">UAV Trajectory Comparison</h4>
     <p style="margin: 5px 0">
         <span style="color: blue; font-weight: bold;">━━━</span> Ground Truth
     </p>
     <p style="margin: 5px 0">
         <span style="color: red; font-weight: bold;">- - -</span> Estimated Trajectory
     </p>
     <p style="margin: 5px 0">
         <svg width="16" height="16" viewBox="0 0 32 32" style="vertical-align: middle;">
             <circle cx="16" cy="16" r="4" fill="blue"/>
         </svg> / 
         <svg width="16" height="16" viewBox="0 0 32 32" style="vertical-align: middle;">
             <circle cx="16" cy="16" r="4" fill="red"/>
         </svg> UAV Start Positions
     </p>
     <hr style="margin: 10px 0">
     <p style="margin: 5px 0"><b>RMSE:</b> {rmse:.2f} m</p>
     <p style="margin: 5px 0"><b>GT Points:</b> {len(ground_truth_clean)}</p>
     <p style="margin: 5px 0"><b>Est Points:</b> {len(estimated_data_unique)}</p>
</div>
'''

m.get_root().html.add_child(folium.Element(legend_html))

# Add layer control
folium.LayerControl().add_to(m)

# Add fullscreen option
plugins.Fullscreen().add_to(m)

# Save map
output_file = 'trajectory_map_visualization.html'
m.save(output_file)
print(f"\nMap saved as '{output_file}'")
print(f"RMSE: {rmse:.2f} meters")
print(f"\nOpen '{output_file}' in your web browser to view the interactive map!")

