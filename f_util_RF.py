import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from fontTools.unicodedata import block
import signal
import sys



# Configure matplotlib backend for Windows 11 with interactive plotting
import os
import threading


# Set environment variable to prevent numpy/scipy Fortran issues
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'

# Check if backend is already set via environment variable (e.g., in Docker)
if 'MPLBACKEND' in os.environ:
    matplotlib.use(os.environ['MPLBACKEND'])
    print(f"Using backend from MPLBACKEND environment variable: {os.environ['MPLBACKEND']}")
    backend_set = True
else:
    # Try to use an interactive backend that works well with Windows 11
    backend_set = False
    try:
        # First try TkAgg as it's most commonly available on Windows
        matplotlib.use('TkAgg')
        print("Using TkAgg backend for interactive plotting")
        backend_set = True
    except (ImportError, ValueError):
        try:
            # Try Qt5Agg if available
            matplotlib.use('Qt5Agg')
            print("Using Qt5Agg backend for interactive plotting")
            backend_set = True
        except (ImportError, ValueError):
            # Fall back to Agg (headless) backend if no GUI backend available
            matplotlib.use('Agg')
            print("Warning: No GUI backend available, using Agg (headless) backend")
            backend_set = True

# Global flag for graceful shutdown
_shutdown_requested = False
_cleanup_called = False

def request_shutdown():
    """Request graceful shutdown of the application"""
    global _shutdown_requested
    _shutdown_requested = True

def is_shutdown_requested():
    """Check if shutdown has been requested"""
    return _shutdown_requested

# Register cleanup function for proper termination
import atexit
import signal
import sys

def cleanup_matplotlib():
    """Clean up matplotlib on program exit"""
    global _cleanup_called
    if _cleanup_called:
        return
    
    try:
        _cleanup_called = True
        # Clear function attributes to reset figure management
        if hasattr(livePlot, 'fig'):
            delattr(livePlot, 'fig')
        if hasattr(livePlot, 'initialized'):
            delattr(livePlot, 'initialized')
        if hasattr(livePlot_radar, 'fig'):
            delattr(livePlot_radar, 'fig')
        if hasattr(livePlot_radar, 'initialized'):
            delattr(livePlot_radar, 'initialized')

        # Close all figures without interactive mode issues
        import matplotlib.pyplot as plt
        plt.close('all')
        print("Matplotlib cleanup completed")
    except:
        pass

def signal_handler(signum, frame):
    """Handle interrupt signals (Ctrl+C, PyCharm stop) gracefully"""
    print(f"\nReceived signal {signum}. Requesting graceful shutdown...")
    request_shutdown()
    cleanup_matplotlib()
    # Don't call sys.exit() immediately - let the main loop handle it
    
# Register cleanup for normal exit
atexit.register(cleanup_matplotlib)

# Enable interactive mode for live plotting
try:
    import matplotlib.pyplot as plt
    plt.ion()
    print("Interactive mode enabled for live plotting")
    print(f"Matplotlib backend: {plt.get_backend()}")
    
    # Test if the backend can actually create a window
    test_fig = plt.figure(999)
    plt.close(test_fig)
    print("Backend test successful - GUI windows should work")
except Exception as e:
    print(f"Warning: Could not enable interactive mode: {e}")
    print("This might mean no GUI backend is available")
    print("Try installing: pip install PyQt5 or pip install tkinter")




# -------------------------------------------------------------------------------------------------------
# Utility functions for the phd_filter.py class
#
# -------------------------------------------------------------------------------------------------------
def _wrap_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def gZ_range_scalar(model, z_range, X, rx_x, rx_y, sigma_r=None):
    """
    Monostatic range likelihood at a single receiver:
    z_range: float (meters)
    X: 4×J particle matrix (state [x, vx, y, vy]^T)
    Uses model.std_range_rf as default noise scale.
    """
    import numpy as np
    if sigma_r is None:
        sigma_r = float(getattr(model, "std_range_rf", 1.0))
    P = X[[0,2], :]
    rhat = np.sqrt((P[0,:]-rx_x)**2 + (P[1,:]-rx_y)**2)
    err = z_range - rhat
    S = sigma_r**2
    g = (1.0/np.sqrt(2*np.pi*S))*np.exp(-0.5*(err*err)/S)
    return g.reshape(1, X.shape[1])

def receive_meas_rfd_rx2doa(*args, **kwargs):
    """DOA generation disabled in rangefinder-only configuration."""
    raise NotImplementedError("DOA path is disabled; use rangefinder fusion instead.")

# Class specification for the target model
class Gen_Target_Model:

    def __init__(self, sigma_v=1.0, std_range=9, std_doppler=6, std_range_rf=4,
                 R=150, beta=1e-5, lambda_c_rfdth=0.005, lambda_c=1e-5):
        """
        Initialize target model with configurable parameters for grid search.
        for the exp 3 the values was 7, 4.5, 5.0 for the sigma_v, std_range, std_doppler sigma_v was 7 R=200
        Args:
            sigma_v: Process noise standard deviation (default: 3.0)
            std_range: Range measurement std deviation in meters (default: 6)
            std_doppler: Doppler measurement std deviation in Hz (default: 4)
            R: Agent search radius in meters (default: 300)
            beta: Measurement degradation factor (default: 1e-5)
            lambda_c_rfdth: Clutter intensity (default: 0.005)
        """

        # Nearly constant velocity motion model
        # x =  [p_x, v_x, p_y, v_y]^T
        self.T = 1.0  # Sampling time (s)
        self.x_dim = 4  # Dimension of state vector
        self.z_dim = 3  # Observation vector: [range_rx1, doppler_rx1, range_rx2]

        #changes in pdRadar function and the filter parameters with ****

        self.A0 = np.array([[1, self.T], [0, 1]])
        self.F = np.vstack((np.hstack((self.A0, np.zeros((2, 2)))), np.hstack((np.zeros((2, 2)), self.A0))))
        self.B0 = np.array([[(self.T ** 2) / 2.0], [self.T / 4.0]]) ## /4
        self.B = np.vstack((np.hstack((self.B0, np.zeros((2, 1)))), np.hstack((np.zeros((2, 1)), self.B0))))
        self.sigma_v = sigma_v # 2 0.5 for simulation / 2.8# Process noise +++ 5 # for simulation
        #self.sigma_v = 3 # 0.5 for simulation / 2.8# Process noise +++ 5 # for real dataset


        '''# read the stds extracted from the AI model
        df = pd.read_csv('./results_with_uncert.csv')

        rng_sig = np.sqrt((df['sigma_r1']**2 + df['sigma_r2']**2)/2)
        dop_sig = np.sqrt((df['sigma_f1']**2 + df['sigma_f2']**2)/2)
        self._sigma_list = list(zip(rng_sig.values, dop_sig.values))

        #keep an index pointer into that list
        self._sigma_idx = 0

        # read the stds extracted from AI model'''


        #the std values
        std_range = std_range #11 +> 6 #11 #std_range_ai_mean #11 for the old data #10.95
        std_doppler = std_doppler #6  +> 4 #6 #std_freq_ai_mean #6 #6.3
        self.std_range_rf = std_range_rf

        # observation model parameters (noisy r/doppler)
        #self.D = np.diag((15,15)) # 5,5 -- 10/2 10/5 5 5 for simulation
        #self.D = np.diag((std_range**2,std_doppler**2, sigma_theta**2)) # for real data 120/40
        # self.D = np.diag((7,5)) # 5 for simulation


        self.R = R  # Agent Radius 150 300
        self.beta = beta# Measurement degradation factor 5E-5 5E-10 -15 5E-5# 1E-5 for simulation
        #self.beta = 1E-5 # for real data
        # Clutter parameters

        self.lambda_c = lambda_c #1e-6 2nd path// for simulation 1e-5 old 1E-6 new

        # Base covariance for passive radar observation [range, doppler]
        self.D_radar = np.diag((std_range**2, std_doppler**2))
        # Dedicated covariance for rangefinder fusion (range_rx1, doppler_rx1, range_rx2)
        self.D_rfd = np.diag((std_range**2, std_doppler**2, self.std_range_rf**2))
        # Backwards compatibility alias (2×2)
        #self.D = self.D_radar

        # 3-D clutter for [r1, f1, r2] (RX2 rangefinder) -- mirror ranges, no angle
        self.range_c_rfdrr = np.array([[0.0, self.R],
                                       [-65,65],
                                       [0.0, self.R]], dtype=float)
        self.lambda_c_rfdrr = 0.05  # reuse radar clutter rate for rangefinder fusion 0.0005
        vol3b = np.prod(self.range_c_rfdrr[:,1] - self.range_c_rfdrr[:,0])
        self.pdf_c_rfdrr  = 1.0 / vol3b
        # Area size
        self.areaX = 300
        self.areaY = 300




# Plot Ground truth datea
def plot_ground_truth(truth, model):
    total_tracks = truth.total_tracks
    colors = plt.cm.get_cmap('rainbow')(np.linspace(0, 1, total_tracks))
    K = truth.K
    labels = range(total_tracks)

    # Create first figure for ground truth trajectory
    fig1 = plt.figure(figsize=(10, 8))
    plt.suptitle('Ground Truth Analysis', fontsize=16)

    # Plot ground truth trajectory
    plt.subplot(2, 1, 1)
    for k in range(1, K+1):
        Xk = truth.X[k]
        Lk = truth.track_list[k]

        for j in range(len(Xk)):
            xk = Xk[j].flatten()
            li = Lk[j]
            if labels.count(li) == 1:
                labels.remove(li)
                plt.plot(xk[0], xk[2], 'o', markersize=8.0, markeredgecolor=colors[li, :], markerfacecolor='g',
                             linewidth=5.0, label=f'Track {li}' if k == 1 else "")
            else:
                plt.plot(xk[0], xk[2], 'o', markersize=5.0, markeredgecolor=colors[li, :],
                             markerfacecolor=colors[li, :], linewidth=1.0)

    plt.grid(True)
    plt.xlim(-200, model.areaX)
    plt.ylim(-200, model.areaY)
    plt.xlabel('x', fontsize=14)
    plt.ylabel('y', fontsize=14)
    plt.title('Ground Truth Trajectory', fontsize=14)
    plt.legend()

    # Plot cardinality
    plt.subplot(2, 1, 2)
    plt.plot(np.arange(1, K+1), truth.N[1:K + 1], linewidth=2.0, color='blue')
    plt.grid(True)
    plt.xlabel('Time step k', fontsize=14)
    plt.ylabel('Number of targets N', fontsize=14)
    plt.title('Cardinality Over Time', fontsize=14)

    plt.tight_layout()
    plt.draw()

    # Show the plot live
    try:
        plt.show(block=False)  # Non-blocking show for live plotting
    except Exception as e:
        print(f"Could not display plot live: {e}")
        plt.draw()  # Fallback to just drawing


# Get next evolution of the target state
def gen_newstate_fn(model, Xd, mode):

    if mode == "noise":
        V = model.sigma_v * np.dot(model.B, np.random.randn(model.B.shape[1], Xd.shape[1]))
    else:
        V = np.zeros((model.B.shape[0], Xd.shape[1]))

    if Xd.size == 0:
        X = np.asarray([])
    else:
        X = np.dot(model.F, Xd) + V # v is noise , here is the state of X from the model
        # here we have to add the nn model [xpred, vxpred, ypred, vypred] and replace the x y predictions
        # also we will get in decimal and convert to meters


    return X

def gen_observation_radar_fn(model, X, mode, u, txx, txy, rx1x, rx1y, radarmlambda, radar_truth):

    if mode == "noise":
        M = X.shape[1]
        P = X[[0, 2], :]
        Pv = X[[1, 3], :]
        Phi = np.zeros((3, M))

        L1 = np.sqrt((rx1x - txx) ** 2 + (rx1y - txy) ** 2)  # BASELINE +> distance from tx

        R1 = np.sqrt((P[0, :] - txx) ** 2 + (P[1, :] - txy) ** 2)
        R21 = np.sqrt((P[0, :] - rx1x) ** 2 + (P[1, :] - rx1y) ** 2)

        # Bistatic range & doppler measurements
        r1 = R1 + R21 - L1
        fd1 = -1 / radarmlambda * ((((P[0, :] - txx) * Pv[0, :] + (P[1, :] - txy) * Pv[1, :]) / np.sqrt(
            (P[0, :] - txx) ** 2 + (P[1, :] - txy) ** 2 )) + (((P[0, :] - rx1x) * Pv[0, :] + (
                    P[1, :] - rx1y) * Pv[1, :]) / np.sqrt((P[0, :] - rx1x) ** 2 + (P[1, :] - rx1y) ** 2)))

        sigma_range_radar = model.D_radar[0, 0] + r1 * model.beta
        sigma_doppler_radar = model.D_radar[1, 1] + (fd1 ** 2) * model.beta

        S_radar = np.array([sigma_range_radar, sigma_doppler_radar])

        W_radar = np.zeros((2, M))

        for i in range(M):
            W_radar[:, i] = np.dot(np.diag(S_radar), np.random.randn(2, 1)).flatten()

    else:
        W_radar = np.zeros((model.D_radar.shape[0], X.shape[1]))

    if X.size == 0:
        Z_radar = np.asarray([])

    else:
        Z_radar = np.zeros((2, X.shape[1]))
        P = X[[0, 2], :]

        Z_radar[0, :] = R1 + R21 - L1
        Z_radar[1, :] = -1 / radarmlambda * ((((P[0, :] - txx) * Pv[0, :] + (P[1, :] - txy) * Pv[1, :]) / np.sqrt(
            (P[0, :] - txx) ** 2 + (P[1, :] - txy) ** 2 )) + (((P[0, :] - rx1x) * Pv[0, :] + (
                    P[1, :] - rx1y) * Pv[1, :]) / np.sqrt(
            (P[0, :] - rx1x) ** 2 + (P[1, :] - rx1y) ** 2)))
        Z_radar = Z_radar + W_radar

    return Z_radar


# Get the measurement likelihood given the target state and control

# Get the measurement likelihood given the target state and control
def gZ_radar(model, z, X, u, z2, txx, txy, rx1x, rx1y, radarmlambda):

    # z[1]=-24.69582688 real sample of data
    # z[0]=103.92805211
    # z[0]=155.89207816
    # z[1]=-34.27175975

    z_vec = np.asarray(z2).reshape(-1, 1)  # accept either 2-D [r,fd] or 3-D [r,fd,theta]
    use_dim = z_vec.shape[0]

    M = X.shape[1]
    P = X[[0, 2], :]
    Pv = X[[1, 3], :]

    Phi = np.zeros((3, M))


    #equations about the radar as in gen_observation_fn

    #radar equations section

    #z= z.reshape(model.z_dim, 1) # generated data from observation function


    L1 = np.sqrt((rx1x - txx) ** 2 + (rx1y - txy) ** 2)  # BASELINE +> distance from tx

    R1 = np.sqrt((P[0, :] - txx) ** 2 + (P[1, :] - txy) ** 2)
    R21 = np.sqrt((P[0, :] - rx1x) ** 2 + (P[1, :] - rx1y) ** 2)

    # Bistatic range & doppler measurements
    r1 = R1 + R21 - L1
    fd1 = -1 / radarmlambda * ((((P[0, :] - txx) * Pv[0, :] + (P[1, :] - txy) * Pv[1, :]) / np.sqrt(
        (P[0, :] - txx) ** 2 + (P[1, :] - txy) ** 2)) + (((P[0, :] - rx1x) * Pv[0, :] + (
            P[1, :] - rx1y) * Pv[1, :]) / np.sqrt((P[0, :] - rx1x) ** 2 + (P[1, :] - rx1y) ** 2)))

    # Add theta (DOA) prediction for the third dimension
    th1 = np.arctan2(P[1, :] - rx1y, P[0, :] - rx1x)

    Phi_radar = np.zeros((2, M))

    Phi_radar[0, :] = r1
    Phi_radar[1, :] = fd1

    sigma_range_radar = (model.D_radar[0, 0]) + ((Phi_radar[0, :]) * model.beta)
    sigma_doppler_radar = (model.D_radar[1, 1]) + (Phi_radar[1, :]* model.beta)

    S_radar = np.array([sigma_range_radar, sigma_doppler_radar])
    S_used = S_radar[:use_dim, :]
    Sinv_radar = 1 / S_used
    err_radar = np.tile(z_vec[:use_dim, :], (1, M)) - Phi_radar[:use_dim, :]  # match dimensionality

    e_sq_radar = np.sum(((err_radar * Sinv_radar) ** 2), 0)

    # Correct diagonal Gaussian normalization for the active dimensions
    log_det_S = np.log(np.prod(S_used, axis=0))  # shape (M,)
    normalizer = -0.5 * use_dim * np.log(2 * np.pi) - 0.5 * log_det_S
    gz_vals_radar = np.exp(- e_sq_radar / 2 + normalizer)
    # (shape: (M,), then reshape to (1, M) if downstream code expects it)
    gz_vals_radar = gz_vals_radar.reshape(1, M)

    return gz_vals_radar


# Get the probability of detection given the target state and control # important for prediction


def pD_radar(model, X, u):

    if X.size == 0:
        Pd = np.asarray([])
    else:
        Pd = np.ones((X.shape[1], 1))
        Pd = np.minimum(1.0, Pd) #++++
        P = X[[0, 2], :]


        distances = np.linalg.norm(P, axis=0)  # Compute Euclidean distances *** # disable for simulation
        max_range = model.R  # Maximum radar range (e.g., 700 m) ***  # disable for simulation


        #Pd[distances > max_range] = 0 # ***  # disable for simulation

        # Reshape to column vector for consistency
        #Pd = Pd.reshape(-1, 1) # ***  # disable for simulation

    return Pd


# Get the probability of survival
def pS(X):

    if X.size == 0:
        Ps = np.asarray([])
    else:
        pS_high = 0.99 #0.9  # High survival probability within area
        pS_low = 0.0    # Zero survival probability outside area
        Ps = np.ones((X.shape[1], 1)) * pS_high

        # Zero survival outside rectangular surveillance region
        # This forces tracking to work only within the defined particle area
        buffer = 5 # No buffer zone
        x, y = X[0, :], X[2, :]  # Extract x and y coordinates
        mask = (x < -buffer) | (x > 300+buffer) | (y < -buffer) | (y > 300+buffer)
        Ps[mask, 0] = pS_low

        # Optional: Add logging for debugging
        # num_outside = np.sum(mask)
        # if num_outside > 0:
        #     print(f"pS: {num_outside} particles have zero survival (outside area)")

    return Ps

def pS2(X):

    if X.size == 0:
        Ps = np.asarray([])
    else:
        pS_high = 0.9 #0.9
        pS_low = 0
        Ps = np.ones((X.shape[1], 1)) * pS_high #0.75 0.99 # probability of survival

        # zero survival outside rectangular region # if we add tracking works only in the particles area
        #buffer=0
        #x, y = X[0, :], X[2, :]
        #mask = (x < -buffer) | (x > 350+buffer) | (y < -buffer) | (y > 350+buffer)
        #Ps[mask, 0] = pS_low



    return Ps

# Legacy measurement generators disabled (rangefinder-only workflow).
def receive_meas(*args, **kwargs):
    raise NotImplementedError("Legacy radar-only measurement generation is disabled.")


def receive_meas2(*args, **kwargs):
    raise NotImplementedError("Legacy dual-radar measurement generation is disabled; use rangefinder fusion instead.")



def showControls(model, u):
    area_x = model.areaX
    area_y = model.areaY

    l_max = model.l_max
    li = np.asarray(range(1, l_max + 1))
    theta_rad = li * (2 * np.pi / l_max)

    d = model.d

    x_move = d.reshape(d.size, 1) * np.cos(theta_rad)
    y_move = d.reshape(d.size, 1) * np.sin(theta_rad)

    move = np.vstack((np.reshape(np.transpose(x_move), (1, x_move.size)),
                      np.reshape(np.transpose(y_move), (1, y_move.size))))

    move += u

    u_vec = np.hstack((u, move))

    xb1 = u_vec[0, :] > area_x
    xb2 = u_vec[0, :] < 0
    xb_f = np.bitwise_or(xb1, xb2)

    yb1 = u_vec[1, :] > area_y
    yb2 = u_vec[1, :] < 0
    yb_f = np.bitwise_or(yb1, yb2)

    inv_c = np.bitwise_or(xb_f, yb_f)
    valid_c = np.logical_not(inv_c)

    u_valid = u_vec[:, np.where(valid_c)[0]]
    u_invalid = u_vec[:, np.where(inv_c)[0]]

    # Create figure with proper management
    fig = plt.figure(figsize=(8, 6))
    plt.plot(u_valid[0, :], u_valid[1, :], '*', markersize=15, linewidth=2, color='blue', label='Valid controls')
    plt.plot(u[0], u[1], 'or', markersize=18, label='Current position')
    if u_invalid.size > 0:
        plt.plot(u_invalid[0, :], u_invalid[1, :], '*r', markersize=15, linewidth=2, label='Invalid controls')

    plt.grid(True)
    plt.xlabel("x", fontsize=14)
    plt.ylabel("y", fontsize=14)
    plt.title("Available Controls", fontsize=16)
    plt.xlim(0, model.areaX)
    plt.ylim(0, model.areaY)
    plt.legend()
    plt.draw()

    # Show the plot live
    try:
        plt.show(block=False)  # Non-blocking show for live plotting
    except Exception as e:
        print(f"Could not display plot live: {e}")
        plt.draw()  # Fallback to just drawing


def getCircle(x, y, r):
    theta = np.linspace(0, 2*np.pi, 100)
    xc = r * np.cos(theta) + x
    yc = r * np.sin(theta) + y

    return xc, yc


# live plot
def livePlot(model, truth, agents, k_, figId,Radar_truth):
    # Create or get the figure
    if (not hasattr(livePlot, 'fig') or
        not hasattr(livePlot.fig, 'number') or
        livePlot.fig.number not in plt.get_fignums()):
        livePlot.fig = plt.figure(figId, figsize=(10, 8))
        livePlot.initialized = False
    else:
        plt.figure(livePlot.fig.number)

    if not livePlot.initialized:
        plt.clf()
        livePlot.initialized = True

    plt.clf()  # Clear current figure

    nAgents = len(agents)
    nTargets = truth.total_tracks
    track_list = truth.track_list

    targetColors = plt.cm.get_cmap('rainbow')(np.linspace(0, 1, nTargets))
    agentColors = plt.cm.get_cmap('brg')(np.linspace(0, 1, nAgents))

    # Plot targets
    for k in range(1, k_+1):
        # Plot ground truth
        Xk = truth.X[k] # maybe we can use radartruth Radar_truth[k]
        Lk = track_list[k]
        for i in range(len(Xk)):
            xk = Xk[i].flatten()
            li = Lk[i]
            plt.plot(xk[0], xk[2], '*', markersize=9.0,
                     markerfacecolor=targetColors[li, :],
                     markeredgecolor=targetColors[li, :],
                     linewidth=1.0, alpha=0.7)

        # Plot estimated
        for j in range(nAgents):
            Xjk = agents[j].Xmat[k]
            if Xjk.size != 0:
                for i in range(Xjk.shape[1]):
                    xjk = Xjk[:, i]
                    color = 'blue' if j == 0 else 'red'
                    plt.plot(xjk[0], xjk[2], 'o',
                             markersize=12.0,
                             markerfacecolor='None',
                             color=color,
                             markeredgecolor='k',
                             linewidth=3.0, alpha=0.8)

    # Plot Agents
    for j in range(len(agents)):
        uj = agents[j].u
        xc, yc = getCircle(uj[0], uj[1], model.R)
        plt.fill(xc, yc, facecolor=agentColors[j, :], alpha=0.2)
        plt.plot(xc, yc, ls='dashed', color='k', linewidth=2)
        plt.plot(uj[0], uj[1], 'o', markersize=6,
                 markeredgecolor=agentColors[j, :],
                 markerfacecolor=agentColors[j, :])

    plt.xlim(-200, model.areaX)
    plt.ylim(-200, model.areaY)
    plt.xlabel('x', fontsize=14)
    plt.ylabel('y', fontsize=14)
    plt.title('Tracking (k=%i)' % k_, fontsize=16)
    plt.grid(True)

    # Interactive plotting for live display
    try:
        plt.draw()
        if not is_shutdown_requested():  # Only pause if shutdown not requested
            plt.pause(0.01)  # Brief pause for live updating
    except KeyboardInterrupt:
        # Handle interruption gracefully
        request_shutdown()
        return False
    except Exception as e:
        # Handle any other plotting errors
        print(f"Warning: Plotting error: {e}")
    
    # Check for shutdown request after plotting
    if is_shutdown_requested():
        print("Shutdown requested - stopping plotting loop")
        return False
    
    return True

def moving_average(x, w):
    return np.convolve(x, np.ones(w), "valid") / w


def livePlot_radar(model, truth, agents, k_, figId, Radar_truth, tx=None, rx1=None, rx2=None):
    # Check for shutdown request before plotting
    if is_shutdown_requested():
        print("Shutdown requested - skipping plot")
        return
    
    # Improved figure management for Windows 11 compatibility
    if (not hasattr(livePlot_radar, 'fig') or
        not hasattr(livePlot_radar.fig, 'number') or
        livePlot_radar.fig.number not in plt.get_fignums()):
        livePlot_radar.fig = plt.figure(figId, figsize=(12, 10))
        livePlot_radar.initialized = False
        # Explicitly show the figure window
        try:
            plt.show(block=False)
        except:
            pass
    else:
        plt.figure(livePlot_radar.fig.number)

    if not livePlot_radar.initialized:
        plt.clf()
        livePlot_radar.initialized = True

    plt.clf()  # Clear current figure

    nAgents = len(agents) # for now one agent
    nTargets = 3 # for now one rogue target
    #track_list = truth.track_list # there we must have the ground truth of radar x and y in meters

    targetColors = plt.cm.get_cmap('rainbow')(np.linspace(0, 1, nTargets))
    agentColors = plt.cm.get_cmap('brg')(np.linspace(0, 1, nAgents))
    Xk=[]
    xjklist = []

    # Plot targets
    for k in range(1, k_+1):

        # Plot ground truth
        #for i in range(len(Xk)):
            #xk = Xk[i].flatten()
            #plt.plot(xk[0], xk[2], '*', markersize=9.0,linewidth=1.0)
        '''Xk = agents[0].radargt[:,k]# maybe we can use radartruth Radar_truth[k]
        plt.plot(Xk[0], Xk[1], '*', color="b",markersize=9.0,linewidth=1.0)
        Xk = agents[1].radargt[:,k]# maybe we can use radartruth Radar_truth[k]
        plt.plot(Xk[0], Xk[1], '*',  color='r',markersize=9.0,linewidth=1.0)
        Xk = agents[2].radargt[:,k]# maybe we can use radartruth Radar_truth[k]
        plt.plot(Xk[0], Xk[1], '*',  color='g',markersize=9.0,linewidth=1.0)'''
        if nAgents==1:
            Xk = agents[0].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color="b", markersize=9.0, linewidth=1.0)
        elif nAgents==2:
            Xk = agents[0].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color="b", markersize=9.0, linewidth=1.0)
            Xk = agents[1].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color='r', markersize=9.0, linewidth=1.0)
        elif nAgents==3:
            Xk = agents[0].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color="b", markersize=9.0, linewidth=1.0)
            Xk = agents[1].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color='r', markersize=9.0, linewidth=1.0)
            Xk = agents[2].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color='g', markersize=9.0, linewidth=1.0)
        else:
            Xk = agents[0].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color="b", markersize=9.0, linewidth=1.0)
            Xk = agents[1].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color='r', markersize=9.0, linewidth=1.0)
            Xk = agents[2].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color='g', markersize=9.0, linewidth=1.0)
            Xk = agents[3].radargt[:, k]  # maybe we can use radartruth Radar_truth[k]
            plt.plot(Xk[0], Xk[1], '*', color='g', markersize=9.0, linewidth=1.0)





        # Plot estimated
        for j in range(nAgents):
            #j=1
            Xjk = agents[j].Xmat[k]
            if Xjk.size != 0:

                for i in range(nAgents): #  Xjk.shape[1]
                    if j==0: #this if statement is to add color to estimations but for two agents
                        i=0
                        xjk = Xjk[:, i]
                        xjklist.append([xjk[0], xjk[2]])
                        plt.plot(xjk[0], xjk[2], 'o',
                                 markersize=12.0,
                                 markerfacecolor='None',
                                 markeredgecolor='k',
                                 linewidth=3.0)
                    else:
                        i=0
                        xjk = Xjk[:, i]
                        xjklist.append([xjk[0], xjk[2]])
                        plt.plot(xjk[0], xjk[2], 'o',
                                 markersize=12.0,
                                 markerfacecolor='None',
                                 markeredgecolor='b',
                                 linewidth=3.0)







    #plot particles
    if k==2 or k==3:
        for j in range(nAgents):
            #j=1
            uj = agents[j].u
            P = agents[j].x_birth[[0, 2], :] # shows the uniform distribution
            P =agents[j].x_predict[[0, 2], :]
            xc, yc =getCircle(uj[0], uj[1], model.R)


            plt.plot(P[0, :], P[1, :], "b+")
            plt.grid(True)
            plt.xlabel("X", fontsize=14)
            plt.ylabel("Y", fontsize=14)
            plt.title("Particles", fontsize=16)

            plt.fill(xc, yc, facecolor="k", alpha=0.1)
            plt.plot(xc, yc, ls='dashed', color='r', linewidth=2)
            plt.plot(uj[0], uj[1], 'o', markersize=6,
                 markeredgecolor="r",
                 markerfacecolor="r")

    # Plot Agents
    for j in range(nAgents):
        #j=1
        uj = agents[j].u
        xc, yc = getCircle(uj[0], uj[1], model.R)
        plt.fill(xc, yc, facecolor=agentColors[j, :], alpha=0.2)
        plt.plot(xc, yc, ls='dashed', color='k', linewidth=2)
        plt.plot(uj[0], uj[1], 'o', markersize=4,
                 markeredgecolor=agentColors[j, :],
                 markerfacecolor=agentColors[j, :])

    # Plot receiver sensor locations as orange dots
    if rx1 is not None and hasattr(rx1, 'x') and hasattr(rx1, 'y'):
        plt.plot(rx1.x, rx1.y, 'o', markersize=8, markerfacecolor='orange',
                 markeredgecolor='black', linewidth=2, label='Passive Radar Sensor')
    if rx2 is not None and hasattr(rx2, 'x') and hasattr(rx2, 'y'):
        plt.plot(rx2.x, rx2.y, 'o', markersize=8, markerfacecolor='orange',
                 markeredgecolor='black', linewidth=2, label='Camera Sensor')




    plt.xlabel('x (meters)', fontsize=14)
    plt.ylabel('y (meters)', fontsize=14)
    plt.title('Radar Tracking (k=%i)' % k_, fontsize=16)
    plt.grid(True)
    plt.legend(loc='upper right', fontsize=10)

    # Interactive plotting for live display
    try:
        plt.draw()
        
        # Try to bring window to front and make it visible (Windows-specific)
        try:
            mngr = plt.get_current_fig_manager()
            if hasattr(mngr, 'window'):
                if hasattr(mngr.window, 'wm_attributes'):
                    # Tkinter backend
                    mngr.window.wm_attributes('-topmost', 1)
                    mngr.window.wm_attributes('-topmost', 0)
                    mngr.window.lift()
                elif hasattr(mngr.window, 'raise_'):
                    # Qt backend
                    mngr.window.raise_()
                    mngr.window.activateWindow()
        except:
            pass  # Ignore if window management fails
            
        if not is_shutdown_requested():  # Only pause if shutdown not requested
            plt.pause(0.01)  # Brief pause for live updating
    except KeyboardInterrupt:
        # Handle interruption gracefully
        request_shutdown()
        return False
    except Exception as e:
        # Handle any other plotting errors
        print(f"Warning: Plotting error: {e}")
    
    # Check for shutdown request after plotting
    if is_shutdown_requested():
        print("Shutdown requested - stopping plotting loop")
        return False
    
    return True


def receive_meas_rfd_rx2range(model, truth, k, u,
                              txx, txy,
                              rx1x, rx1y,
                              rx2x, rx2y,
                              radarmlambda, Radar_truth,
                              sigma_r=None):
    """
    Build Z (3×M_k) with columns [r1, fd1, r2] at time k.
    RX1 gives (r1,fd1) (same geometry as gZ_radar for RX1),
    RX2 gives monostatic range r2.
    """
    import numpy as np

    if sigma_r is None:
        sigma_r = float(getattr(model, "std_range_rf", 1.0))

    Nk = len(Radar_truth[k])
    if Nk == 0:
        return np.zeros((3,0))

    Xk_list = Radar_truth[k]
    Xk = np.transpose(np.asarray(Xk_list)).reshape((model.x_dim, Nk))

    Pd = pD_radar(model, Xk, u)[:,0]
    keep = (np.random.rand(Nk) < Pd)

    cols = []
    for i in range(Nk):
        if not keep[i]:
            continue
        X = Xk[:, i].reshape(model.x_dim, 1)
        P = X[[0,2], :]
        V = X[[1,3], :]

        # RX1: bistatic (r1, fd1)
        Rtx  = np.sqrt((P[0,0]-txx)**2 + (P[1,0]-txy)**2)
        Rrx1 = np.sqrt((P[0,0]-rx1x)**2 + (P[1,0]-rx1y)**2)
        L1   = np.sqrt((rx1x-txx)**2 + (rx1y-txy)**2)
        r1   = Rtx + Rrx1 - L1
        fd1  = -(1.0/radarmlambda)*( ((P[0,0]-txx)*V[0,0] + (P[1,0]-txy)*V[1,0]) / max(Rtx, 1e-9)
                                   + ((P[0,0]-rx1x)*V[0,0] + (P[1,0]-rx1y)*V[1,0]) / max(Rrx1,1e-9) )

        # RX2: monostatic range
        r2 = np.sqrt((P[0,0]-rx2x)**2 + (P[1,0]-rx2y)**2)

        # Add noise (reuse your model covariance conventions)
        cov_radar = getattr(model, "D_radar", np.eye(2))
        r1  = r1  + np.random.normal(0.0, float(np.sqrt(cov_radar[0,0])))
        fd1 = fd1 + np.random.normal(0.0, float(np.sqrt(cov_radar[1,1])))
        r2  = r2  + np.random.normal(0.0, float(sigma_r))

        cols.append(np.array([[r1],[fd1],[r2]]))

    return np.hstack(cols) if len(cols) else np.zeros((3,0))
