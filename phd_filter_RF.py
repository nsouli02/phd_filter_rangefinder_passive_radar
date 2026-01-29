import matplotlib.pyplot as plt
import f_util_RF as f_util_rf
import numpy as np
import math
from scipy.stats import poisson

# -------------------------------------------------------------------------------------------------------
# Python Implementation of:
#   Sequential monte-Carlo Probability Hypothesis Density Filter (SMC-PHD)
#   plus information theoretic Sensor Control via the maximization of the Renyi Divergence
#
# Savvas Papaioannou, Aug 2018
# -------------------------------------------------------------------------------------------------------


class Phd_Filter:

    def __init__(self, model, truth, u, txx, txy, rx1x, rx1y,rx2x,rx2y, radarmlambda,Radar_truth,zradar_measurements,target_radar_gt,isradar, J_max=600000, J_target=600000):
        """
        PHD Filter initialization with configurable particle counts for grid search.

        Args:
            model: Target motion model
            truth: Ground truth trajectory
            u: Initial search area center
            txx, txy: Transmitter x,y coordinates
            rx1x, rx1y: Receiver 1 x,y coordinates
            rx2x, rx2y: Receiver 2 x,y coordinates
            radarmlambda: Radar wavelength
            Radar_truth: Ground truth radar data
            zradar_measurements: Radar measurements
            target_radar_gt: Target ground truth positions
            isradar: Radar mode flag
            J_max: Maximum number of particles (default: 400000)
            J_target: Target number of particles (default: 400000)
        """

        # Filter settings - GRID SEARCH PARAMETERS
        self.__J_max = J_max
        self.__J_target = J_target
        self.__model = model
        self.__truth = truth
        self.u = u

        # Filter internal parameters
        self.w_update = np.spacing(1).reshape(1, 1)
        self.w_update_radar=np.spacing(1).reshape(1, 1)
        self.x_update = np.array([0.1, 0, 0.1, 0]).reshape(4, 1) # itan 0.1
        #self.x_update = np.array([u[0,0], 0, u[1,0], 0]).reshape(4, 1) # itan 0.1

        self.w_predict = np.array([])
        self.x_predict = np.array([])

        # Filter instant values

        self.X = np.array([])
        self.N = 0

        # Filter history
        self.Xmat = [[]]
        self.Nmat = [[]]
        self.Umat = [[]]
        self.txx = txx
        self.txy = txy
        self.rx1x = rx1x
        self.rx1y = rx1y
        print("o receiver 1 ine:", self.rx1x, self.rx1y) # se metra apo decimal degrees
        self.rx2x = rx2x
        self.rx2y = rx2y
        print("o receiver 2 ine", self.rx2x, self.rx2y) # se metra apo decimal degrees
        self.radarmlambda=radarmlambda
        self.radar_truth=Radar_truth
        self.zradar_measurements=zradar_measurements
        self.radargt=target_radar_gt
        self.phd_type=isradar
        self.x_birth=[]

    # Filter combined predict-update-estimate step
    def run(self, k):

        # Predict target evolution
        self.predict()


        # Update filter according control and measurements
        self.update(k)

        # Resample move
        self.resample()

        # State estimation step
        self.X, self.N = self.state_setimation(self.x_update, self.w_update,self.w_update_radar)

        # Save
        self.Xmat.append(self.X)
        self.Nmat.append(self.N)
        self.Umat.append(self.u)

        return

    # PHD prediction step (low-level method)
    # (this method does not alters any internal variables)
    def f_predict(self, x_update, w_update, u):

        pS_vals = f_util_rf.pS(x_update) # get the survival probability

        x_pred = f_util_rf.gen_newstate_fn(self.__model, x_update, "noise") # get the states

        w_pred = pS_vals * w_update # (phi/q)*w (1st step of prediction the predicted weights) (eq 29)

        d = np.sqrt(np.sum((u - x_pred[[0, 2], :]) ** 2, 0)) # euclidean diastance but using the control parameter here

        r_ind = np.where(d < self.__model.R/2)[0]

        if r_ind.size != 0:
            x_pred = x_pred[:, r_ind].reshape(self.__model.x_dim, r_ind.shape[0])
            w_pred = w_pred[r_ind, 0].reshape(r_ind.shape[0], 1)
        else:
            x_pred = np.array([])
            w_pred = np.array([])

        l_comp, w_b, m_b, P_b = self.__birthDensity() # initialize the weights of births and the means

        #x_birth = self.__gauss_mix(w_b, m_b, P_b, l_comp * self.__J_target)
        x_birth = self.__uniform(w_b, m_b, P_b, l_comp * self.__J_target)


        self.x_birth=x_birth

        d = np.sqrt(np.sum((u - x_birth[[0, 2], :]) ** 2, 0)) # sum of values over the column axis # why we are using the distance as metric for the radius ?



        r_ind = np.where(d < self.__model.R)[0] # self.R or why we can predict only in this radius?

        if r_ind.size != 0:
            x_birth = x_birth[:, r_ind].reshape(self.__model.x_dim, r_ind.shape[0])
        w_birth = sum(w_b) * np.ones((x_birth.shape[1], 1)) / x_birth.shape[1] # 2nd step the birth weights generated

        if w_pred.size == 0:
            x_predict = x_birth
            w_predict = w_birth
        else:
            x_predict = np.hstack((x_pred, x_birth))
            w_predict = np.vstack((w_pred, w_birth))

        return x_predict, w_predict

    def f_predict2(self, x_update, w_update, u):
        """
        Predict step with aggressive out‐of‐bounds suppression, and
        ensure self.x_birth is always a numpy array (not a list).
        """


        # ─────────────────────────────────────────────────────────
        # Guarantee x_birth is always a numpy array of shape (x_dim, 0)
        # before we do anything else (so livePlot_radar can index it).
        self.x_birth = np.empty((self.__model.x_dim, 0))
        # ─────────────────────────────────────────────────────────

        # 1) Survival‐weight on old state
        pS_old = f_util_rf.pS(x_update).flatten()  # (N,)

        # 2) CV + noise propagation
        x_pred = f_util_rf.gen_newstate_fn(self.__model, x_update, "noise")  # (x_dim, N)

        # 3) Non‐linear “p‐exponent” shrink onto R‐circle
        delta = x_pred - x_update  # (x_dim, N)
        dx = x_pred[0, :] - u[0]
        dy = x_pred[2, :] - u[1]
        d = np.sqrt(dx * dx + dy * dy)  # (N,)
        R = self.__model.R
        outside = (d > R)
        if np.any(outside):
            p = 2.0  # exponent for stronger clamp
            scale = (R / d[outside]) ** p
            delta[0, outside] *= scale
            delta[2, outside] *= scale
            x_pred = x_update + delta

        # 4) Soft survival decay based on post‐predict distance
        Δ = 20.0 #20.0
        d_post = np.sqrt((x_pred[0, :] - u[0]) ** 2 + (x_pred[2, :] - u[1]) ** 2)
        pS_out = np.clip(1 - (d_post - R) / Δ, 0.0, 1.0)
        pS_vals = np.minimum(pS_old, pS_out)
        w_pred = (pS_vals.reshape(-1, 1) * w_update)

        # 5) Hard‐gate at R + Δ
        gate_R = R + Δ
        keep = np.where(d_post < gate_R)[0]
        if keep.size:
            x_pred = x_pred[:, keep]
            w_pred = w_pred[keep, 0].reshape(-1, 1)
        else:
            x_pred = np.empty((self.__model.x_dim, 0))
            w_pred = np.empty((0, 1))

        # 6) Birth‐particle generation + gating
        l_comp, w_b, m_b, P_b = self.__birthDensity()
        x_birth = self.__uniform(w_b, m_b, P_b, int(l_comp * self.__J_target))
        # Soft‐gate births to same circle
        dx_b = x_birth[0, :] - u[0]
        dy_b = x_birth[2, :] - u[1]
        d_b = np.sqrt(dx_b * dx_b + dy_b * dy_b)
        keep_b = np.where(d_b < gate_R)[0]
        if keep_b.size:
            x_birth = x_birth[:, keep_b]
        # Ensure x_birth is stored as numpy for livePlot
        self.x_birth = x_birth
        if x_birth.shape[1] > 0:
            w_birth = sum(w_b) * np.ones((x_birth.shape[1], 1)) / x_birth.shape[1]
        else:
            w_birth = np.empty((0, 1))

        # 7) Combine predicted + birth sets
        if w_pred.size == 0:
            x_predict = x_birth
            w_predict = w_birth
        else:
            x_predict = np.hstack((x_pred, x_birth))
            w_predict = np.vstack((w_pred, w_birth))

        return x_predict, w_predict

    # PHD prediction (high-level method)
    # (this method updates class variables)
    def predict(self):

        self.x_predict, self.w_predict = self.f_predict(self.x_update, self.w_update, self.u)

        return

    # PHD update step (low-level method)
    # (this method does not alters any internal variables)
    def f_update(self, x_predict, w_predict, Z, u, Z_actual2):

        lambda_c = self.__model.lambda_c
        pdf_c = self.__model.pdf_c

        print(f"Z shape: {None if isinstance(Z, list) else getattr(Z, 'shape', None)}, Z_actual2 shape: {getattr(Z_actual2, 'shape', None)}")

        if self.phd_type=="radar":
            M=Z_actual2.shape[1]
        else:
            M = Z.shape[1]

        dim = x_predict.shape[1]
        pD_vals_radar = f_util_rf.pD_radar(self.__model, x_predict, u)



        pseudo_likelihood_radar = 1 - pD_vals_radar

        if M != 0:
            for m in range(M):
                if self.phd_type == "radar":
                    # Extract per-radar measurement for target m as [range, doppler]
                    # z1 = np.array([Z_actual2[1, m], Z_actual2[0, m]])
                    z1 = Z_actual2[0:2,m]
                    # z2 = np.array([Z_actual2[3, m], Z_actual2[2, m]])
                    z2 = Z_actual2[2:4,m]
                    # Compute per-radar likelihoods and combine in log-domain for stability
                    ml1 = f_util_rf.gZ_radar(self.__model, Z[0:2, 0] if hasattr(Z, 'shape') else np.zeros((2,1)),
                                           x_predict, u, z1, self.txx, self.txy, self.rx1x, self.rx1y, self.radarmlambda)
                    ml2 = f_util_rf.gZ_radar(self.__model, Z[2:4, 0] if hasattr(Z, 'shape') else np.zeros((2,1)),
                                           x_predict, u, z2, self.txx, self.txy, self.rx2x, self.rx2y, self.radarmlambda)

                    log_ml1 = np.log(np.maximum(ml1, np.spacing(1)))
                    log_ml2 = np.log(np.maximum(ml2, np.spacing(1)))
                    meas_likelihood_radar = np.exp(log_ml1 + log_ml2)
                else:
                    meas_likelihood = f_util_rf.gZ_radar(self.__model, Z[:, m], x_predict, u, Z_actual2[:, m],
                                                      self.txx, self.txy, self.rx1x, self.rx1y, self.radarmlambda)

                if self.phd_type == "radar":
                    pL_radar = pD_vals_radar * meas_likelihood_radar.reshape(dim, 1)
                    pseudo_likelihood_radar += pL_radar / (lambda_c * pdf_c + np.dot(pL_radar.reshape(1, dim), w_predict))
                else:
                    pL = pD_vals_radar * meas_likelihood.reshape(dim, 1)
                    pseudo_likelihood += pL / (lambda_c * pdf_c + np.dot(pL.reshape(1, dim), w_predict))

        if self.phd_type == "radar":
            pseudo_likelihood_radar[np.where(pseudo_likelihood_radar < np.spacing(1))] = np.spacing(1)
        else:
            pseudo_likelihood[np.where(pseudo_likelihood < np.spacing(1))] = np.spacing(1)

        if self.phd_type == "radar":
            w_update_radar = pseudo_likelihood_radar * w_predict
        else:
            w_update = pseudo_likelihood * w_predict


        x_update = x_predict



        return x_update, w_update_radar

    # PHD update step (high-level method)
    # (this method updates class variables)
    def update(self, k):

        '''##added for the adaptive uncertainty

        std_range, std_doppler = self.__model._sigma_list[self.__model._sigma_idx]
        # advance the pointer on the target model
        self.__model._sigma_idx = (self.__model._sigma_idx + 1) % len(self.__model._sigma_list)

        # set measurement‐noise covariance for this step
        self.D = np.diag((np.sqrt(std_range) ** 2, np.sqrt(std_doppler) ** 2))

        print('to D ine, self.D', self.D)

        ## uncertainty'''

        if self.phd_type == "radar_rfd_rx2doa_real":
            import numpy as np
            Zk = np.asarray(self.zradar_measurements[k])  # (3, M_k): [r, fd, theta]
            if Zk.ndim == 1:
                if Zk.size != 3:
                    raise ValueError("Expected [r, fd, theta]")
                Zk = Zk.reshape(3, 1)
            if Zk.shape[0] != 3:
                raise ValueError(f"Expected (3, M_k); got {Zk.shape}")

            # clean + convert DOA if given in degrees
            good = np.all(np.isfinite(Zk), axis=0)
            Zk = Zk[:, good]
            th = Zk[2, :].copy()
            if np.any(np.abs(th) > 2 * np.pi):  # heuristic: looks like degrees
                th = np.deg2rad(th)
            Zk[2, :] = (th + np.pi) % (2 * np.pi) - np.pi
            self.x_update, self.w_update = self.f_update_rfd_rx2doa(self.x_predict, self.w_predict, Zk, self.u)
            # print(self.w_update)
            
            return


        if self.phd_type == "radar_rfd_rx2range_real":
            import numpy as np
            Zk = np.asarray(self.zradar_measurements[k])  # (3, M_k): [r1, f1, r2]
            if Zk.ndim == 1:
                if Zk.size != 3:
                    raise ValueError("Expected [r1, f1, r2]")
                Zk = Zk.reshape(3,1)
            if Zk.shape[0] != 3:
                raise ValueError(f"Expected (3, M_k); got {Zk.shape}")

            good = np.all(np.isfinite(Zk), axis=0)
            Zk = Zk[:, good]
            self.x_update, self.w_update = self.f_update_rfd_rx2range(self.x_predict, self.w_predict, Zk, self.u)
            return
        if self.zradar_measurements is None and self.phd_type in ("radar_rfd_rx2doa", "radar_doa"):
            # Build Z3 = [r; fd; theta] using the truth/sim
            Z3 = f_util_rf.receive_meas_rfd_rx2doa(self.__model, self.__truth, k, self.u,
                                               self.txx, self.txy,
                                               self.rx1x, self.rx1y,
                                               self.rx2x, self.rx2y,
                                               self.radarmlambda, self.radar_truth)
            # Joint update (defined just below)
            self.x_update, self.w_update = self.f_update_rfd_rx2doa(self.x_predict, self.w_predict, Z3, self.u)
            return


        if self.zradar_measurements is None and self.phd_type in ("radar_rfd_rx2range",):
            Z3 = f_util_rf.receive_meas_rfd_rx2range(self.__model, self.__truth, k, self.u,
                                                     self.txx, self.txy,
                                                     self.rx1x, self.rx1y,
                                                     self.rx2x, self.rx2y,
                                                     self.radarmlambda, self.radar_truth)
            self.x_update, self.w_update = self.f_update_rfd_rx2range(self.x_predict, self.w_predict, Z3, self.u)
            return
        # Build per-receiver measurement matrix across all targets at time k
        # Desired shape: [[doppler_rec1...], [range_rec1...], [doppler_rec2...], [range_rec2...]]
        # Example for 2 targets: [[d1,d2],[r1,r2],[d1,d2],[r1,r2]]
        keys = [name for name in self.zradar_measurements.keys() if name.startswith('target')]
        keys.sort(key=lambda s: int(s[6:]) if s[6:].isdigit() else 0)

        dop1_list = []
        rng1_list = []
        dop2_list = []
        rng2_list = []
        for name in keys:
            m = self.zradar_measurements[name][:, :, k]  # shape (2 receivers, 2 features)
            # feature order in dict is [[R, D], [R, D]]
            r1, d1 = float(m[0, 0]), float(m[0, 1])
            r2, d2 = float(m[1, 0]), float(m[1, 1])
            dop1_list.append(d1)
            rng1_list.append(r1)
            dop2_list.append(d2)
            rng2_list.append(r2)

        Z_actual2 = np.vstack((
            np.array(dop1_list, dtype=float),
            np.array(rng1_list, dtype=float),
            np.array(dop2_list, dtype=float),
            np.array(rng2_list, dtype=float)
        ))
        # Z_actual2 = Z_actual2.T
        print("Z_actual2 (by receiver: [D1; R1; D2; R2]):", Z_actual2)


        # Get actual measurements ? or predict the observation ?removed ----
        #C, Zradar = f_util.receive_meas(self.__model, self.__truth, k, self.u, self.txx, self.txy, self.rx1x, self.rx1y,self.radarmlambda,self.radar_truth)

        ### added new ++++
        C, Zradar = f_util_rf.receive_meas2(self.__model, self.__truth, k, self.u,
                                        self.txx, self.txy, self.rx1x, self.rx1y,
                                        self.radarmlambda, self.radar_truth,
                                        self.rx2x, self.rx2y)
        ### added new

        self.x_update, self.w_update = self.f_update(self.x_predict, self.w_predict, Zradar, self.u, Z_actual2)

        return


    # Extract target states
    def state_setimation(self, x_update, w_update,w_update_radar):
        #print(np.floor(np.sum(w_update)))


        mode_index = np.argmax(w_update)
        mode_count = mode_index  # In this example, mode index corresponds to target count
        # You might need to adjust parameters based on your specific scenario
        mean_count = np.sum(w_update)
        est_cardinality = int(round(np.sum(w_update))) # to measure the targets
        print("Estimated targets:", est_cardinality)
        #poisson_expected_count = poisson.ppf(0.4, mean_count)  # Using median as an estimate
        #print(" Expected Number of Targets:", poisson_expected_count)

        if np.sum(w_update) > 0.5: # 0.5

            x_c, I_c = self.__clustering(x_update, w_update, 1)
            x_dim = self.__model.x_dim
            N = 0
            X = []
            for j in range(len(x_c)):
                xj = x_c[j]
                idx_j = np.asarray(I_c[j], dtype=np.int32)
                if np.sum(w_update[idx_j]) > 0.5: # 0.5 fine tune this 
                    X.append(xj)
                    N += 1

            X = np.asarray(np.transpose(X)).reshape(x_dim, N)

        else:
            X = np.array([])
            N = 0

        return X, N

    # Importance resampling method
    def resample(self):
        x_update = self.x_update
        w_update = self.w_update
        # print(f"[DEBUG] {w_update}")

        if self.phd_type=="radar":
            J_s = np.min([int(np.ceil(np.sum(w_update) * self.__J_target)), self.__J_max])
        else:
            J_s = np.min([int(np.ceil(np.sum(w_update) * self.__J_target)), self.__J_max])

        w_ = (w_update / sum(w_update)).flatten()

        idx = np.random.choice(w_update.shape[0], J_s, True, w_)

        x_resampled = x_update[:, idx]
        w_resampled = np.sum(w_update) * np.ones((J_s, 1)) / J_s

        self.x_update = x_resampled
        self.w_update = w_resampled

        return

    # Helper method to extract point estimates from the PHD
    def __clustering(self, X, w, ite):

        x_c = []
        I_idx = []
        Ns = X.shape[1]
        big_I = np.asarray(range(Ns), dtype=np.int32)
        lc = 0

        while big_I.size != 0:
            lc += 1
            length = big_I.size
            i = int(np.round(np.random.rand(1)[0] * (length - 1)))
            xc_cur = X[:, big_I[i]].reshape(X.shape[0], 1)
            d = np.sum((np.tile(xc_cur, (1, length)) - X[:, big_I]) ** 2, 0)
            idx_sort = np.argsort(d, axis=None)
            w_acc = 0
            I_idx_temp = []
            for k in range(length):
                w_acc += w[big_I[idx_sort[k]], 0] #old line 
                if w_acc <= 1: #old line
                    I_idx_temp.append(big_I[idx_sort[k]])
                else:
                    break
            I_idx_temp = np.asarray(I_idx_temp)
            big_I = np.setdiff1d(big_I, I_idx_temp)

            I_idx.append([])
            x_c.append([])

            I_idx[(lc-1)] = (I_idx_temp)
            x_c[(lc-1)] = np.dot(X[:, I_idx[(lc-1)]], w[I_idx[(lc-1)]]) / np.sum(w[I_idx[(lc-1)]])

        L = lc
        for m in range(ite):

            I_idx = []
            for ii in range(L):
                I_idx.append([])
            w_acc = np.zeros(L)

            for i in range(Ns):
                x = X[:, i].reshape(X.shape[0], 1)
                x_c_mat = np.asarray(np.transpose(x_c)).reshape(X.shape[0], L)
                d = (np.sum((np.tile(x, (1, L)) - x_c_mat) ** 2, 0))
                idx_sort = np.argsort(d, axis=None)
                k = 0


                while w_acc[idx_sort[k]] + w[i, 0] > 1:
                    k += 1
                    if k > L:
                        L += 1
                        x_c.append([])
                        x_c[L-1] = X[:, i].reshape(X.shape[0], 1)
                        idx_sort = np.hstack((idx_sort, [L-1]))
                        w_acc = np.hstack((w_acc, [0]))
                        I_idx.append([])
                        break
                w_acc[idx_sort[k]] += w[i, 0]
                I_idx[idx_sort[k]].append(i)

            for l in range(L):
                x_c[l] = np.dot(X[:, I_idx[l]], w[I_idx[l]]) / np.sum(w[I_idx[l]])

        return x_c, I_idx

    # Multi-variate normal random generator
    def __rand_mvn(self, mu, P, ns):
        U = np.linalg.cholesky(P)
        mu = mu.reshape(self.__model.x_dim, 1)


        #X = np.tile(mu, (1, ns)) + np.dot(U, np.random.randn(mu.shape[0], ns)) #gaussian mixture

        X = np.empty((ns,4))
        X[:,0] = np.random.uniform(mu[0]-self.__model.R, mu[0]+self.__model.R, size=ns)
        X[:,1] = np.random.uniform(-7,7,size=ns)
        X[:,2] = np.random.uniform(mu[2]-self.__model.R, mu[2]+self.__model.R, size=ns)
        X[:,3] = np.random.uniform(-7,7,size=ns)
        X=X.T

        return X

    def __uniform(self,w, mu, P, n):
        '''X = np.empty((n,4))
        X[:,0] = np.random.uniform(mu[0][0], mu[0][0]+self.__model.R, size=n)
        X[:,1] = np.random.uniform(-20,20,size=n)
        X[:,2] = np.random.uniform(mu[0][2], mu[0][2]-self.__model.R, size=n)
        X[:,3] = np.random.uniform(-20,20,size=n)
        X=X.T''' #for simulation
        aold=+100
        bold=-60

        a=-4 #15
        b=-16 #-15
        CENTERX=5  #5
        CEENTERY=10

        X = np.empty((n, 4))
        X[:,0] = np.random.uniform(CENTERX+a, CENTERX+(self.__model.R/2.2), size=n) #+100 old data r/1.2/80 new 50 r/1.8
        X[:,1] = np.random.uniform(-15,15,size=n)
        X[:,2] = np.random.uniform(CEENTERY+b, CEENTERY-(self.__model.R/2.2), size=n) #-60 old data/30 new -20
        X[:,3] = np.random.uniform(-15,15,size=n)
        X = X.T

        return X

    def __uniform2(self, w, mu, P, n):
        """
        Beam‐concentrated birth sampler, fully self‐contained:

          • All `n` births lie within a narrow DVB-T antenna beam of width 10°,
            centered at 60° azimuth (hardcoded here). You can adjust `beam_dir`
            or `beam_width` below as needed.

          • Particles are placed in polar coordinates (r, θ) where
              θ ∼ Uniform(beam_dir – beam_width/2,  beam_dir + beam_width/2)
              r ∼ Uniform(0, R)
            and (x, y) = (cx + r*cosθ, cy + r*sinθ), with (cx, cy) = mu[0][0,0], mu[0][2,0].

          • Velocities (vx, vy) are Uniform(−10, +10).

        No external variables beyond `self`, `mu`, and `self.__model.R` are required.
        """

        # -----------------------------
        # 1) Hard‐coded beam parameters
        # -----------------------------
        beam_dir   = 325.0 * np.pi / 180.0   # 60° in radians 330
        beam_width = 50.0 * np.pi / 180.0   # 10° total aperture in radians

        # -----------------------------
        # 2) Unpack center (cx, cy) & radius R
        # -----------------------------
        mu0 = mu[0]                 # mu is a list; mu[0] is a 4×1 array
        cx  = float(mu0[0, 0])+40    # x-coordinate of center 80 +20
        cy  = float(mu0[2, 0])-40      # y-coordinate of center 50 -30
        R   = self.__model.R/3      # maximum sensing radius

        # -----------------------------
        # 3) Draw angles θ ∈ [beam_dir – beam_width/2, beam_dir + beam_width/2]
        # -----------------------------
        theta_min = beam_dir - (beam_width / 2.0)
        theta_max = beam_dir + (beam_width / 2.0)
        thetas = theta_min + np.random.rand(n) * (theta_max - theta_min)

        # -----------------------------
        # 4) Draw radii r ∈ [0, R]
        # -----------------------------
        radii = np.random.rand(n) * R

        # -----------------------------
        # 5) Convert to Cartesian (x, y)
        # -----------------------------
        xs = cx + radii * np.cos(thetas)
        ys = cy + radii * np.sin(thetas)

        # -----------------------------
        # 6) Draw velocities vx, vy ∈ [−10, +10]
        # -----------------------------
        vx = np.random.uniform(-10, 10, size=n)
        vy = np.random.uniform(-10, 10, size=n)

        # -----------------------------
        # 7) Assemble into (4 × n) array
        # -----------------------------
        X = np.zeros((4, n))
        X[0, :] = xs
        X[1, :] = vx
        X[2, :] = ys
        X[3, :] = vy

        return X

    def __uniform4(self, w, mu, P, n):
        """
        Beam‐concentrated birth sampler, fully self‐contained:

          • All `n` births lie within a narrow DVB-T antenna beam of width 10°,
            centered at 60° azimuth (hardcoded here). You can adjust `beam_dir`
            or `beam_width` below as needed.

          • Particles are placed in polar coordinates (r, θ) where
              θ ∼ Uniform(beam_dir – beam_width/2,  beam_dir + beam_width/2)
              r ∼ Uniform(0, R)
            and (x, y) = (cx + r*cosθ, cy + r*sinθ), with (cx, cy) = mu[0][0,0], mu[0][2,0].

          • Velocities (vx, vy) are Uniform(−10, +10).

        No external variables beyond `self`, `mu`, and `self.__model.R` are required.
        """

        # -----------------------------
        # 1) Hard‐coded beam parameters
        # -----------------------------
        beam_dir   = 325.0 * np.pi / 180.0   # 60° in radians 330
        beam_width = 30.0 * np.pi / 180.0   # 10° total aperture in radians

        # -----------------------------
        # 2) Unpack center (cx, cy) & radius R
        # -----------------------------
        mu0 = mu[0]                 # mu is a list; mu[0] is a 4×1 array
        cx  = +20    # x-coordinate of center 80 +20
        cy  = -30      # y-coordinate of center 50 -30
        R   = self.__model.R/2.5        # maximum sensing radius

        # -----------------------------
        # 3) Draw angles θ ∈ [beam_dir – beam_width/2, beam_dir + beam_width/2]
        # -----------------------------
        theta_min = beam_dir - (beam_width / 2.0)
        theta_max = beam_dir + (beam_width / 2.0)
        thetas = theta_min + np.random.rand(n) * (theta_max - theta_min)

        # -----------------------------
        # 4) Draw radii r ∈ [0, R]
        # -----------------------------
        radii = np.random.rand(n) * R

        # -----------------------------
        # 5) Convert to Cartesian (x, y)
        # -----------------------------
        xs = cx + radii * np.cos(thetas)
        ys = cy + radii * np.sin(thetas)

        # -----------------------------
        # 6) Draw velocities vx, vy ∈ [−10, +10]
        # -----------------------------
        vx = np.random.uniform(-10, 10, size=n)
        vy = np.random.uniform(-10, 10, size=n)

        # -----------------------------
        # 7) Assemble into (4 × n) array
        # -----------------------------
        X = np.zeros((4, n))
        X[0, :] = xs
        X[1, :] = vx
        X[2, :] = ys
        X[3, :] = vy

        return X

    def __uniform5(self, w, mu, P, n):
        """
        Improved uniform birth particle sampler for better target estimation:

        • Uses birth mean locations from mu parameter for intelligent particle placement
        • Uses birth covariance information from P parameter to control particle spread
        • Centers spatial distribution at coordinates (-50, -20) for optimal coverage
        • Generates more realistic velocity distributions based on target dynamics
        • Maintains compatibility with existing function signature

        Key improvements over __uniform:
        - Actually uses mu and P parameters instead of ignoring them
        - Centers distributions around expected birth locations
        - Uses covariance-based spread control for more realistic uncertainty
        - Fixed spatial distribution centered at (-50, -20) for consistent placement
        - More realistic velocity distributions based on target motion models

        Parameters:
        - w: birth weights (used for compatibility, not directly used in sampling)
        - mu: list of birth mean vectors [px, vx, py, vy] for each component
        - P: list of birth covariance matrices for each component
        - n: total number of particles to generate

        Returns:
        - X: (4, n) array of birth particles [px, vx, py, vy]
        """

        # Handle edge case of no particles requested
        if n <= 0:
            return np.empty((4, 0))

        # Use specified center position for particle distribution
        center_pos = np.array([-50.0, -20.0])  # [px, py] center coordinates

        # Determine number of birth components
        n_components = len(mu)

        # Distribute particles across components (weighted by birth weights if available)
        if n_components > 0 and len(w) > 0:
            # Use birth weights to determine how many particles per component
            component_weights = np.array(w) / np.sum(w) if np.sum(w) > 0 else np.ones(n_components) / n_components
            particles_per_component = np.floor(component_weights * n).astype(int)

            # Distribute remaining particles to ensure total is exactly n
            remainder = int(n - np.sum(particles_per_component))
            if remainder > 0:
                # Add remainder particles to components with highest fractional parts
                fractional_parts = (component_weights * n) - particles_per_component
                extra_indices = np.argsort(fractional_parts)[-remainder:]
                particles_per_component[extra_indices] += 1
        else:
            # Equal distribution if no weights available
            particles_per_component = np.ones(n_components, dtype=int) * (n // n_components)
            remainder = n % n_components
            if remainder > 0:
                particles_per_component[:remainder] += 1

        # Ensure we don't exceed total particles requested
        particles_per_component = np.minimum(particles_per_component, n)
        total_assigned = np.sum(particles_per_component)
        if total_assigned < n:
            # Add remaining particles to first component
            particles_per_component[0] += (n - total_assigned)

        # Generate particles for each component
        X_components = []
        start_idx = 0

        for comp_idx in range(n_components):
            particles_this_comp = particles_per_component[comp_idx]

            if particles_this_comp <= 0:
                continue

            # Extract birth location and covariance for this component
            mu_comp = mu[comp_idx]  # Shape: (4, 1) - [px, vx, py, vy]
            P_comp = P[comp_idx]    # Shape: (4, 4) - covariance matrix

            # Extract position mean and covariance
            mu_pos = mu_comp[[0, 2], 0]  # [px_mean, py_mean]
            P_pos = P_comp[np.ix_([0, 2], [0, 2])]  # Position covariance submatrix

            # Extract velocity mean and covariance
            mu_vel = mu_comp[[1, 3], 0]  # [vx_mean, vy_mean]
            P_vel = P_comp[np.ix_([1, 3], [1, 3])]  # Velocity covariance submatrix

            # Generate position particles using multivariate normal distribution
            try:
                # Use Cholesky decomposition for efficient sampling
                L_pos = np.linalg.cholesky(P_pos)
                pos_noise = np.dot(L_pos, np.random.randn(2, particles_this_comp))
                pos_particles = mu_pos.reshape(2, 1) + pos_noise
            except np.linalg.LinAlgError:
                # Fallback to uniform if covariance matrix is not positive definite
                pos_spread = np.sqrt(np.diag(P_pos)) * 2  # 2-sigma spread
                pos_particles = np.zeros((2, particles_this_comp))
                pos_particles[0, :] = np.random.uniform(
                    mu_pos[0] - pos_spread[0], mu_pos[0] + pos_spread[0], particles_this_comp
                )
                pos_particles[1, :] = np.random.uniform(
                    mu_pos[1] - pos_spread[1], mu_pos[1] + pos_spread[1], particles_this_comp
                )

            # Generate velocity particles using multivariate normal distribution
            try:
                L_vel = np.linalg.cholesky(P_vel)
                vel_noise = np.dot(L_vel, np.random.randn(2, particles_this_comp))
                vel_particles = mu_vel.reshape(2, 1) + vel_noise
            except np.linalg.LinAlgError:
                # Fallback to uniform if covariance matrix is not positive definite
                vel_spread = np.sqrt(np.diag(P_vel)) * 2  # 2-sigma spread
                vel_particles = np.zeros((2, particles_this_comp))
                vel_particles[0, :] = np.random.uniform(
                    mu_vel[0] - vel_spread[0], mu_vel[0] + vel_spread[0], particles_this_comp
                )
                vel_particles[1, :] = np.random.uniform(
                    mu_vel[1] - vel_spread[1], mu_vel[1] + vel_spread[1], particles_this_comp
                )

            # Apply spatial constraints relative to center position
            distances_from_center = np.sqrt(
                (pos_particles[0, :] - center_pos[0])**2 +
                (pos_particles[1, :] - center_pos[1])**2
            )

            # Filter particles to be within reasonable range of center
            max_reasonable_distance = self.__model.R * 1.5  # Allow some margin beyond sensor range
            valid_indices = distances_from_center <= max_reasonable_distance

            if np.sum(valid_indices) == 0:
                # If no particles are valid, create fallback particles around center
                fallback_positions = np.zeros((2, particles_this_comp))
                fallback_positions[0, :] = np.random.uniform(
                    center_pos[0] - self.__model.R * 0.8,
                    center_pos[0] + self.__model.R * 0.8,
                    particles_this_comp
                )
                fallback_positions[1, :] = np.random.uniform(
                    center_pos[1] - self.__model.R * 0.8,
                    center_pos[1] + self.__model.R * 0.8,
                    particles_this_comp
                )
                pos_particles = fallback_positions
                vel_particles = np.random.uniform(-8, 8, (2, particles_this_comp))  # Reasonable velocity range
            else:
                # Keep only valid particles
                pos_particles = pos_particles[:, valid_indices]
                vel_particles = vel_particles[:, valid_indices]

                # If we lost too many particles, generate additional ones around center
                remaining_needed = particles_this_comp - pos_particles.shape[1]
                if remaining_needed > 0:
                    additional_positions = np.zeros((2, remaining_needed))
                    additional_positions[0, :] = np.random.uniform(
                        center_pos[0] - self.__model.R * 0.8,
                        center_pos[0] + self.__model.R * 0.8,
                        remaining_needed
                    )
                    additional_positions[1, :] = np.random.uniform(
                        center_pos[1] - self.__model.R * 0.8,
                        center_pos[1] + self.__model.R * 0.8,
                        remaining_needed
                    )
                    additional_velocities = np.random.uniform(-8, 8, (2, remaining_needed))

                    # Combine with existing valid particles
                    pos_particles = np.hstack([pos_particles, additional_positions])
                    vel_particles = np.hstack([vel_particles, additional_velocities])

            # Assemble component particles
            X_comp = np.zeros((4, particles_this_comp))
            X_comp[0, :] = pos_particles[0, :]  # x positions
            X_comp[1, :] = vel_particles[0, :]  # x velocities
            X_comp[2, :] = pos_particles[1, :]  # y positions
            X_comp[3, :] = vel_particles[1, :]  # y velocities

            X_components.append(X_comp)

        # Combine all component particles
        if X_components:
            X = np.hstack(X_components)
        else:
            # Fallback: generate particles around center if no components
            X = np.zeros((4, n))
            X[0, :] = np.random.uniform(
                center_pos[0] - self.__model.R * 0.8,
                center_pos[0] + self.__model.R * 0.8,
                n
            )
            X[1, :] = np.random.uniform(-8, 8, n)
            X[2, :] = np.random.uniform(
                center_pos[1] - self.__model.R * 0.8,
                center_pos[1] + self.__model.R * 0.8,
                n
            )
            X[3, :] = np.random.uniform(-8, 8, n)

        return X

    def __uniform3(self, w, mu, P, n):
        X = np.empty((n, 4))
        # Extract scalars from the 4×1 “mu[0]” array:
        cx = float(mu[0][0, 0])  # mu[0] is shape (4,1) → take element (0,0)
        cy = float(mu[0][2, 0])  # same: element (2,0)

        X[:, 0] = np.random.uniform(cx + 110, cx + (self.__model.R / 1.2), size=n)
        X[:, 1] = np.random.uniform(-10, 10, size=n)
        X[:, 2] = np.random.uniform(cy - 50, cy - (self.__model.R / 1.2), size=n)
        X[:, 3] = np.random.uniform(-10, 10, size=n)
        X = X.T
        return X



    # Gaussian mixture generator
    def __gauss_mix(self, w, mu, P, n):

        X = np.zeros((self.__model.x_dim, n))
        w = w / np.sum(w)
        nc = w.size

        components = np.random.choice(nc, n, True, w)
        ns = np.zeros(nc, dtype=np.int32)





        for c in range(nc):
            ns[c] = int(components[np.where(components == c)].size)

        startpt = 0
        for i in range(nc):
            endpt = startpt + ns[i]
            X[:, startpt:endpt] = self.__rand_mvn(mu[i], P[i], ns[i])
            startpt = endpt


        return X

    # Computes birth particles
    def __birthDensity(self):
        R = self.__model.R
        u = self.u
        l_comp = 5## 5
        vari = np.diag([2, 1.5,2, 1.5]) # x_birth sparsity using gaus mixture 3.8 2
        vari = np.diag([4.5, 2.7,4.5, 2.7]) #dronedata

        vari = np.diag([10, 2,10, 2]) # dronedata2




        circumference = 2 * math.pi * R
        num_particles = int(circumference / 20)   #20 indicates the distance between two different particle classes
        angle = 2 * np.pi / num_particles


        circumference2 = 2 * math.pi * R/3.5
        num_particles2 = int(circumference2 / 20)   #20 indicates the distance between two different particle classes
        angle2 = 2 * np.pi / num_particles2

        circumference3 = 2 * math.pi * R / 1.5
        num_particles3 = int(circumference3 / 20)  # 20 indicates the distance between two different particle classes
        angle3 = 2 * np.pi / num_particles3

        l_comp = num_particles+num_particles2+num_particles3+1

        l_comp = 1## 5



        w_birth = np.zeros(l_comp)
        m_birth = []
        P_birth = []

        for i in range(l_comp):
            m_birth.append([])
            P_birth.append([])

        '''w_birth[0] = 1.0 / 100

        m_birth[0] = np.array([[u[0, 0] + R/14], [0], [u[1, 0]], [0]])



        #w_birth[1] = 1.0 / 1000
        #m_birth[1] = np.array([[u[0, 0]+60 ], [0], [u[1, 0]- 60], [0]])

        w_birth[1] = 1.0 / 100
        m_birth[1] = np.array([[u[0, 0] + R/15 +10], [0], [u[1, 0]-R/15], [0]])


        #w_birth[3] = 1.0 / 1000
        #m_birth[3] = np.array([[u[0, 0] - R/15], [0], [u[1, 0]+R/15], [0]])


        w_birth[2] = 1.0 / 100
        m_birth[2] = np.array([[u[0, 0]+ R / 20], [0], [u[1, 0]+R/10], [0]])

        w_birth[3] = 1.0 / 100
        m_birth[3] = np.array([[u[0, 0]- R / 20], [0], [u[1, 0]+R/10], [0]])

        w_birth[4] = 5.0 / 1000
        m_birth[4] = np.array([[180], [0], [-210], [0]])

        w_birth[5] = 1.0 / 1000
        m_birth[5] =np.array([[142], [0], [-157], [0]])


        #w_birth[7] = 1.0 / 1000
        #m_birth[7] = np.array([[185], [0], [-245], [0]]) #-210'''




        j=2
        if j==1:
            m_birth[0] = np.array([[200], [0], [-170], [0]])

            w_birth[1] = 1.0 / 100
            m_birth[1] = np.array([[200], [0], [-200], [0]])

            w_birth[2] = 1.0 / 100
            m_birth[2] = np.array([[200], [0], [-240], [0]])

            w_birth[3] = 1.0 / 100
            m_birth[3] = np.array([[200], [0], [-290], [0]])

            w_birth[4] = 1.0 / 100
            m_birth[4] = np.array([[240], [0], [-180], [0]])

            w_birth[5] = 1.0 / 100
            m_birth[5] = np.array([[240], [0], [-210], [0]])

            w_birth[6] = 1.0 / 100
            m_birth[6] = np.array([[240], [0], [-250], [0]])

            w_birth[7] = 1.0 / 100
            m_birth[7] = np.array([[240], [0], [-280], [0]])

            w_birth[8] = 1.0 / 100
            m_birth[8] = np.array([[280], [0], [-190], [0]])

            w_birth[9] = 1.0 / 100
            m_birth[9] = np.array([[280], [0], [-220], [0]])

            w_birth[10] = 1.0 / 100
            m_birth[10] = np.array([[280], [0], [-260], [0]])

            w_birth[11] = 1.0 / 100
            m_birth[11] = np.array([[280], [0], [-290], [0]])

            w_birth[12] = 1.0 / 100
            #m_birth[12] = np.array([[310], [0], [-310], [0]])
            m_birth[12] = np.array([[280], [0], [-290], [0]])


            w_birth[13] = 1.0 / 100
            m_birth[13] = np.array([[140], [0], [-150], [0]])

            w_birth[14] = 1.0 / 100
            m_birth[14] = np.array([[170], [0], [-200], [0]])

        if j==2:
            w_birth[0] = 1.0 / 100
            m_birth[0] = np.array([[u[0, 0]], [0], [u[1, 0]], [0]])
            #m_birth[0] = np.array([[u[0, 0]+R/5], [0], [u[1, 0]], [0]])

            '''w_birth[1] = 1.0 / 100
            m_birth[1] = np.array([[u[0, 0]], [0], [u[1, 0]-R/2], [0]])

            w_birth[2] = 1.0 / 100
            m_birth[2] = np.array([[u[0, 0]], [0], [u[1, 0] + R/2 ], [0]])

            w_birth[3] = 1.0 / 100
            m_birth[3] = np.array([[u[0, 0]], [0], [u[1, 0] - R/2 ], [0]])
            m_birth[3] = np.array([[u[0, 0]-R/3], [0], [u[1, 0]], [0]])

            w_birth[4] = 1.0 / 100
            m_birth[4] = np.array([[u[0, 0]], [0], [u[1, 0]], [0]])'''

            '''w_birth[5] = 1.0 / 100
            m_birth[5] = np.array([[u[0, 0]+ R / 3], [0], [u[1, 0] + R / 3], [0]])

            w_birth[6] = 1.0 / 10
            m_birth[6] = np.array([[u[0, 0]+ R / 3], [0], [u[1, 0] - R / 3], [0]])

            w_birth[7] = 1.0 / 10
            m_birth[7] = np.array([[u[0, 0]- R / 3], [0], [u[1, 0] - R / 3], [0]])

            w_birth[8] = 1.0 / 100
            m_birth[8] = np.array([[u[0, 0]-R / 3], [0], [u[1, 0] + R / 3], [0]])




            #----------------

            w_birth[9] = 1.0 / 100
            m_birth[9] = np.array([[u[0, 0]+ R / 1.5], [0], [u[1, 0] + R / 3], [0]])

            w_birth[10] = 1.0 / 10
            m_birth[10] = np.array([[u[0, 0] + R / 1.5], [0], [u[1, 0] - R / 3], [0]])

            w_birth[11] = 1.0 / 100
            m_birth[11] = np.array([[u[0, 0] + R / 1.5], [0], [u[1, 0]], [0]])

            w_birth[12] = 1.0 / 100
            m_birth[12] = np.array([[u[0, 0] - R / 1.5], [0], [u[1, 0] + R / 3], [0]])

            w_birth[13] = 1.0 / 10
            m_birth[13] = np.array([[u[0, 0] - R / 1.5], [0], [u[1, 0] - R / 3], [0]])

            w_birth[14] = 1.0 / 100
            m_birth[14] = np.array([[u[0, 0] - R / 1.5], [0], [u[1, 0]], [0]])

            ###-----
            w_birth[15] = 1.0 / 100
            m_birth[15] = np.array([[125], [0], [-180], [0]])

            w_birth[16] = 1.0 / 100
            m_birth[16] = np.array([[40], [0], [-70], [0]])'''










            #w_birth[3] = 1.0 / 100
            #m_birth[3] = np.array([[240], [0], [-230], [0]])

            #w_birth[0] = 1.0 / 100
            #m_birth[0] = np.array([[355], [0], [-400], [0]])

            #w_birth[1] = 1.0 / 100
            #m_birth[1] = np.array([[160], [0], [-160], [0]])

            '''for ii in range(num_particles):
                w_birth[ii] = 1.0 / 100
                if ii == 0:
                    m_birth[ii] = np.array([[u[0, 0]], [0], [u[1, 0]], [0]])
                m_birth[ii] = np.array([[u[0, 0] + ((R-R/7) * np.cos((ii-1) * angle))], [0], [u[1, 0] - (R/30 + (R-R/7) * np.sin((ii - 1) * angle))], [0]])
            w_birth[num_particles] = 1.0 / 100
            m_birth[num_particles] = np.array([[u[0, 0]], [0], [u[1, 0]], [0]])

            for ii in range(num_particles2):
                w_birth[num_particles+ii+1] = 1.0 / 100
                if ii == 0:
                    m_birth[num_particles+ii+1] = np.array([[u[0, 0]], [0], [u[1, 0]], [0]])
                m_birth[num_particles+ii+1] = np.array([[u[0, 0] + ((R/3.5-R/25) * np.cos((ii-1) * angle2))], [0], [u[1, 0] - (R/105 + (R/3.5-R/25) * np.sin((ii - 1) * angle2))], [0]])

            for ii in range(num_particles3):
                w_birth[num_particles+num_particles2+ii+1] = 1.0 / 100
                if ii == 0:
                    m_birth[num_particles+num_particles2+ii+1] = np.array([[u[0, 0]], [0], [u[1, 0]], [0]])
                m_birth[num_particles+num_particles2+ii+1] = np.array([[u[0, 0] + ((R/1.5-R/11) * np.cos((ii-1) * angle3))], [0], [u[1, 0] - (R/45 + (R/1.5-R/11) * np.sin((ii - 1) * angle3))], [0]])'''









        for i in range(l_comp):
            P_birth[i] = np.dot(vari, vari)

        return l_comp, w_birth, m_birth, P_birth

    # Computation of the Renyi Divergence for the SMC-PHD filter
    def __r_RenyiDiv(self, P, Q, a):

        b = 1 - a
        r = np.sum(Q) + (a/b) * np.sum(P) - (1/b) * np.sum((P**a) * (Q**b))

        return r

    def __plotParticles(self, x_predict, u):
        P = x_predict[[0, 2], :]

        xc, yc = f_util_rf.getCircle(u[0], u[1], self.__model.R)
        plt.ion()
        plt.figure(100)
        #plt.show()
        plt.pause(1)

        plt.plot(P[0, :], P[1, :], "b+")
        plt.grid(True)
        plt.xlabel("X", fontsize=14)
        plt.ylabel("Y", fontsize=14)
        plt.title("Particles", fontsize=16)

        plt.fill(xc, yc, facecolor="k", alpha=0.1)
        plt.plot(xc, yc, ls='dashed', color='r', LineWidth=2)
        plt.plot(u[0], u[1], 'o', MarkerSize=6,
                 markeredgecolor="r",
                 markerfacecolor="r")

        plt.draw()


    def f_update_rfd_rx2range(self, x_predict, w_predict, Z3, u):
        """
        Joint PHD update for columns z_m = [r1, f1, r2]^T.
        RX1 -> gZ_radar on (r1,f1) ; RX2 -> gZ_range_scalar on r2. Multiply them.
        """
        lambda_c = getattr(self.__model, "lambda_c_rfdrr", getattr(self.__model, "lambda_c_rfdth", self.__model.lambda_c))
        pdf_c  = getattr(self.__model, "pdf_c_rfdrr",  getattr(self.__model, "pdf_c_rfdth",  getattr(self.__model, "pdf_c", None)))

        Pd = f_util_rf.pD_radar(self.__model, x_predict, u).reshape(-1)  # (J,)
        pseudo = (1.0 - Pd)

        if Z3 is not None and Z3.size:
            M = Z3.shape[1]
            for m in range(M):
                r1 = float(Z3[0, m])
                f1 = float(Z3[1, m])
                r2 = float(Z3[2, m])

                z_rfd = np.array([[r1],[f1]])
                g_rfd = f_util_rf.gZ_radar(self.__model, z_rfd, x_predict, u, z_rfd,
                                           self.txx, self.txy, self.rx1x, self.rx1y, self.radarmlambda).reshape(-1)

                g_r2  = f_util_rf.gZ_range_scalar(self.__model, r2, x_predict, self.rx2x, self.rx2y).reshape(-1)

                # Use log-domain computation for numerical stability (avoid multiplying very small numbers)
                log_g_rfd = np.log(np.maximum(g_rfd, np.spacing(1)))
                log_g_r2 = np.log(np.maximum(g_r2, np.spacing(1)))

                # Apply weighting: increase range finder influence (weight > 1 gives more weight to range finder)
                range_finder_weight = 0.7  # Strongly favor range finder over radar
                radar_weight = 0.3         # Reduce radar influence
                g = np.exp(log_g_rfd*radar_weight + log_g_r2*range_finder_weight)
                #g = g_rfd * g_r2  # Can cause numerical underflow with very small values 
                pL = Pd * g
                denom = lambda_c * pdf_c + np.dot(pL, w_predict.reshape(-1))
                pseudo = pseudo + pL / max(denom, 1e-12)

        w_update = (pseudo * w_predict.reshape(-1)).reshape(-1,1)
        x_update = x_predict
        return x_update, w_update
