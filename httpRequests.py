import os
import time

import requests

# Load from environment variables with fallback defaults
KEY = os.environ.get("KEY", "")
NAME = os.environ.get("NAME", "")
SERVER_IP = os.environ.get("SERVER_IP", "172.20.81.83")
SERVER_PORT = os.environ.get("SERVER_PORT", "8002")
SERVER_FULL_PATH = os.environ.get("SERVER_FULL_PATH", f"http://{SERVER_IP}:{SERVER_PORT}/")

# Debug: Print loaded configuration
print(f"[httpRequests] Server config loaded:")
print(f"  SERVER_IP: {SERVER_IP}")
print(f"  SERVER_PORT: {SERVER_PORT}")
print(f"  SERVER_FULL_PATH: {SERVER_FULL_PATH}")
print(f"  KEY: {'(set)' if KEY else '(empty)'}")
print(f"  NAME: {'(set)' if NAME else '(empty)'}")


def postConnectSignalReceiver(_requestData):
    """
    Create or update receiver on the server.
    Returns: (success: bool, data: dict or None, error_msg: str or None)
    """
    url = f"http://{SERVER_FULL_PATH}api/signal/create_or_update_receiver"
    
    try:
        response = requests.post(url, json=_requestData, timeout=10)
        response.raise_for_status()  # Raises an HTTPError for bad responses (4xx, 5xx)
        
        # Try to parse JSON response
        try:
            data = response.json()
            print(f"✓ Request successful: {url}")
            return True, data, None
        except ValueError as json_err:
            print(f"⚠ Warning: Server responded but invalid JSON: {json_err}")
            return True, None, "Invalid JSON response"
            
    except requests.exceptions.ConnectionError:
        print(f"✗ Connection Error: Server not reachable at {url}")
        print("  → Check if the server is running and the IP/PORT are correct")
        return False, None, "Server not reachable"
        
    except requests.exceptions.Timeout:
        print(f"✗ Timeout Error: Server at {url} did not respond within 10 seconds")
        return False, None, "Request timeout"
        
    except requests.exceptions.HTTPError as http_err:
        status_code = http_err.response.status_code if http_err.response else "unknown"
        print(f"✗ HTTP Error {status_code}: {http_err}")
        try:
            error_detail = http_err.response.json() if http_err.response else {}
            print(f"  Server response: {error_detail}")
        except:
            pass
        return False, None, f"HTTP {status_code} error"
        
    except requests.exceptions.RequestException as e:
        print(f"✗ Request Error: {e}")
        return False, None, str(e)


def postSaveDroneLocation(_requestData):
    """
    Save drone location to the server.
    Returns: (success: bool, error_msg: str or None)
    """
    url = f"http://{SERVER_FULL_PATH}api/signal/save_drone_location"
    
    try:
        response = requests.post(url, json=_requestData, timeout=10)
        
        # Check if response is successful (2xx status codes)
        if response.status_code >= 200 and response.status_code < 300:
            # Optionally validate response
            try:
                data = response.json()
                # print(f"✓ Drone location saved: lat={_requestData.get('latitude', 'N/A')}, lon={_requestData.get('longitude', 'N/A')}")
                return True, None
            except ValueError:
                # Response is OK but not JSON (might be expected)
                return True, None
        else:
            print(f"⚠ Server returned status {response.status_code} for drone location")
            return False, f"HTTP {response.status_code}"
            
    except requests.exceptions.ConnectionError:
        print(f"✗ Connection Error: Cannot reach server at {url}")
        print("  → Drone location not saved (server offline)")
        return False, "Server not reachable"
        
    except requests.exceptions.Timeout:
        print(f"✗ Timeout: Server at {url} did not respond in time")
        return False, "Request timeout"
        
    except requests.exceptions.RequestException as e:
        print(f"✗ Error saving drone location: {e}")
        return False, str(e)
    
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False, f"Unexpected error: {str(e)}"
        
