import numpy as np
import torch
import os
from scipy.constants import constants
from scipy import signal
import math
#import uhd
#from uhd import libpyuhd as lib
import sympy
import scipy
import pymap3d as pm
import csv
from sympy.printing.aesaracode import aesara_function


class radar:
    
    def __init__(self,fc,fs,CPI,RDM_Rmax,RDM_Vmax,V_min_ecas):
        self.fc             = fc
        self.fs             = fs
        self.mlambda        = constants.speed_of_light/self.fc
        self.CPI            = CPI
        self.NCPI           = int(self.CPI * self.fs)
        self.RDM_Rmax       = RDM_Rmax
        self.RDM_Vmax       = RDM_Vmax
        self.Rmax_clutter   = RDM_Rmax
        self.V_min          = V_min_ecas
        self.V_max          = RDM_Vmax
        self.min_Doppler    = 2 * self.V_min/self.mlambda
        self.Ta             = 1 / self.min_Doppler
        self.Ts             = math.pow((2*self.V_max / self.mlambda + 1 / (2 * self.Ta)),-1 ) 
        
        self.Ns             = math.floor(self.Ts * self.fs)
        self.correlationfactor= 4

        if ( (self.Ns % 2) != 0 ):
            self.Ns = self.Ns -1

        self.Na             = math.floor(self.Ta * self.fs) 
        if ( (self.Na % 2) != 0 ):
            self.Na = self.Na -1
        
        self.data_type      = torch.complex64
        self.device         = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu') # define cuda if gpu available otherwise run on cpu
        # Align PyTorch CPU threading with OMP setting (if on CPU)
        try:
            if self.device.type == 'cpu':
                n_threads = int(os.getenv('OMP_NUM_THREADS', os.cpu_count() or 1))
                torch.set_num_threads(max(1, n_threads))
                # Limit inter-op threads to avoid oversubscription
                torch.set_num_interop_threads(min(4, max(1, n_threads)))
        except Exception:
            pass

    def ECAS(self,sref,st):
        K = math.floor(self.Rmax_clutter / (constants.speed_of_light/self.fs) )
        Nint = len(sref)
        self.Nint = Nint
        Ns = self.Ns
        Na = self.Na

        if ( (Nint % Ns) != 0 ):
            newNCPI = math.floor(Nint / Ns) * Ns
            sref = sref[0:newNCPI]
            st   = st[0:newNCPI]
            Nint = len(sref)
            self.Nint = Nint

        self.corr_len = int(1*Na+1)
        M = torch.zeros((K,K),dtype=self.data_type,device=self.device)
        Bs = int(Nint/Ns)
        secas = torch.zeros(Nint,dtype=self.data_type,device=self.device)

        NPRI = math.ceil(self.correlationfactor * self.RDM_Rmax * self.fs / constants.speed_of_light)
        self.NPRI = NPRI
        sref_extended = torch.zeros(Na+Nint,dtype=self.data_type,device=self.device)
        sref_extended[math.floor(Na/2):math.floor(Na/2)+Nint] = sref
        stg_extended = torch.zeros(Na+Nint,dtype=self.data_type,device=self.device)
        stg_extended[math.floor(Na/2):math.floor(Na/2)+Nint] = st
        
        for ii in range(Bs):
            ind1 = int(Ns/2 + (ii)*Ns)
            ind2 = int(ind1 + Na -1)+1
            ind3 = int((ii)*Ns)
            ind4 = int(ind3 + Ns-1)+1

            c1 = self.getXcorr(stg_extended[ind1:ind2], sref_extended[ind1:ind2],self.corr_len)
            c1 = c1[ int((self.corr_len-1)/2)  : int((self.corr_len-1)/2 + K)]
            temp1 = self.getXcorr(sref_extended[ind1:ind2],sref_extended[ind1:ind2],self.corr_len)
            temp1 = temp1[ int((self.corr_len-1)/2 - (K-1)):int( (self.corr_len-1)/2 + K  )]
            
            for jj in range(K):
                mtemp = torch.roll(temp1,jj)
                M[:,jj] = mtemp[K-1:K+K]
            
            a = (torch.linalg.inv(M)) @ c1
        
            sig1 = sref[ind3:ind4]
            mlen = len(sig1)

            ffta = self.getFFT(a,mlen,0)
            fft_sig1 = self.getFFT(sig1,mlen,0)
        
            temp = torch.multiply(ffta,fft_sig1)
            mtemp = torch.fft.ifft(temp)
            
            secas[ind3:ind4] = st[ind3:ind4] - mtemp
        return  secas
  
    def RDM(self,sref,secas):
        PRI = self.NPRI / self.fs
        PRF = 1 / PRI
        NCPI = math.floor(self.Nint / self.NPRI) * self.NPRI
        
        self.corr_len1 = 2 * self.NPRI -1
        sr = sref[0 : NCPI]
        stg = secas[0: NCPI]

        sr  = self.reshape_fortran(sr , ( self.NPRI, int(NCPI/self.NPRI)  ))
        stg = self.reshape_fortran(stg , ( self.NPRI, int(NCPI/self.NPRI) ))

        RDM = torch.zeros(( math.floor(self.NPRI/self.correlationfactor),len(sr[0]) ),dtype=self.data_type,device=self.device) # giati dia 4 ?
        # window = torch.blackman_window(len(sr[0]))
        # window = torch.hamming_window(len(sr[0]))
        window = torch.kaiser_window(len(sr[0]))
        fft_sr = torch.fft.fft(sr*window,n=self.corr_len1,axis=0)
        fft_stg = torch.fft.fft(stg*window,n=self.corr_len1,axis=0)
    
        mul = torch.multiply(fft_stg,fft_sr.conj())  # actualy here we get the samples delay
        ifft_mul = torch.fft.ifft(mul,axis=0)
        ifft_mul = torch.fft.fftshift(ifft_mul,axis=0)
        RDM = ifft_mul[int((self.corr_len1-1)/2) : int((self.corr_len1-1)/2) + math.floor(self.NPRI/self.correlationfactor),:]

        fd_max = 2 * self.RDM_Vmax / self.mlambda
    
    
        RDM = torch.fft.fft(RDM*window,axis=1)
        RDM = torch.fft.fftshift(RDM,axis = 1)

        fftbin = PRF / len(RDM[0])
        maxFD = math.ceil(fd_max/fftbin)
        zeroDopp_ind = math.ceil( len(RDM[0])/2 )
        RDM = RDM[:,zeroDopp_ind - maxFD:zeroDopp_ind+maxFD]
        range_axis = len(RDM) * np.linspace(0,1,len(RDM))*constants.speed_of_light /self.fs
        doppler_axis = fd_max * np.linspace(-1,1,len(RDM[0]))
        return range_axis,doppler_axis,RDM

    def cfar(self,RDM,tc,gc,Pfa):
        ### RDM = INPUT RANGE DOPPLER MAP ###
        ### tc = number of training cells ###
        ### gc = number of guard cells ###
        ### pfa = propability of false alarm ###

        wind_len = tc+gc
        frame = torch.ones((2*(wind_len)+1,2*(wind_len)+1))
        inner_frame = torch.zeros((2*(gc)+1,2*gc+1))
        frame[tc:wind_len+gc+1,tc:wind_len+gc+1]=inner_frame # KERNEL FOR NOISE POWER ESTIMATION

        out = torch.tensor(signal.convolve2d(RDM,frame,mode='same')) # 2D CONVOLUTION
        N=len(frame)**2-(2*gc+1)**2 #number of training cells to divide over N
        alpha = N*(Pfa ** (-1/N) - 1 )
        out = out/N *alpha # THRESHOLD 
        output_frame = RDM>out # COMPARE WITH THRESHOLD true/false matrix

        return output_frame.long() # true/false to 0-1



    def get_target_info(cfar_frame,doppler_axis,range_axis):

        trgs = []
        
        kern1 = torch.tensor((0,-1))
        kern2 = torch.tensor((-1,0))
        kern3 = torch.tensor((1,0))
        kern4 = torch.tensor((0,1))
        kern5 = torch.tensor((1,1))
        kern6 = torch.tensor((-1,-1))
        kern7 = torch.tensor((1,-1))
        kern8 = torch.tensor((-1,1))

        ind = (cfar_frame == 1).nonzero(as_tuple = False) # all measurements
        num_of_detections = len(ind)

        for ii in range(num_of_detections):
            flag = 0
            mut = ind[ii]  # measurement under test
            
            if ii == 0:
                trgs.append([]) # register 1st target
                trgs[-1].append(mut)
            
            else:

                for jj in range(len(trgs)):

                    for kk in range(len(trgs[jj])):
                        temp = trgs[jj][kk] - mut
                        if torch.all(torch.eq(temp,kern1) ) or torch.all(torch.eq(temp,kern2) ) or torch.all(torch.eq(temp,kern3) ) or torch.all(torch.eq(temp,kern4) ) or torch.all(torch.eq(temp,kern5) ) or torch.all(torch.eq(temp,kern6) ) or torch.all(torch.eq(temp,kern7) ) or torch.all(torch.eq(temp,kern8) ):
                            trgs[jj].append(mut) # mut belongs to a target already detected
                            flag = 1
                            break

                    if flag == 1:
                        break

                if flag == 0:
                    trgs.append([])
                    trgs[-1].append(mut) # Register new target

        # trgs_final = []
        doppler_final = []
        range_final = []
        for ii in range(len(trgs)):
            temp1 = 0
            temp2 = 0
            for kk in range(len(trgs[ii])):
                temp1 = temp1 + doppler_axis[ int(trgs[ii][kk][1])]
                temp2 = temp2 + range_axis[ int(trgs[ii][kk][0])]
            temp1 = temp1 / len(trgs[ii])
            temp2 = temp2 / len(trgs[ii])
            doppler_final.append(temp1)
            range_final.append(temp2)


        return len(trgs), doppler_final,range_final                    









    ###### local functions #####
    def reshape_fortran(self,x, shape):
        if len(x.shape) > 0:
            x = x.permute(*reversed(range(len(x.shape))))
        return x.reshape(*reversed(shape)).permute(*reversed(range(len(shape))))
    
    def getFFT(self,input,fftlen,ax):
        out = torch.fft.fft(input,n=fftlen,axis=ax)
        return out
    
    def getXcorr(self,delayed_signal,reference_signal,fftlen):
    
        fft_delayed = self.getFFT(delayed_signal,fftlen,0)
        fft_reference = self.getFFT(reference_signal,fftlen,0)
        out = torch.multiply(fft_delayed,fft_reference.conj())
        out1 = torch.fft.ifft(out)
        out2 = torch.fft.fftshift(out1)
        return out2
    
class receiver:
    
    def __init__(self,serial,fc,fs,channels,gain):
        self.serial     = serial
        self.fc         = fc
        self.fs         = fs
        self.channels   = channels
        self.gain       = gain
        self.rx         = self.setup_usrp(self.serial,self.fc,self.fs,self.channels,self.gain)         
    
    def setup_usrp(self,serial,fc,fs,channels,gain):
        usrp = uhd.usrp.MultiUSRP(serial)
        for chan in channels:
            usrp.set_rx_rate(fs,chan)
            usrp.set_rx_freq(lib.types.tune_request(fc),chan)
            usrp.set_rx_gain(gain,chan)
        return usrp

    def get_streamer(self,rx,chan):
        st_args = lib.usrp.stream_args("fc32" , "sc16")
        st_args.channels = chan
        metadata = lib.types.rx_metadata()
        streamer = rx.get_rx_stream(st_args)
        return streamer,metadata

    def getSamples(self,CPI):
        streamer, metadata = self.get_streamer(self.rx,self.channels)
        num_samps = int(CPI * self.fs)
        mresult = np.empty((len(self.channels), num_samps), dtype=np.complex64)
        recv_buffer=None
        recv_buffer = np.zeros((len(self.channels), 50000), dtype=np.complex64)
        recv_samps = 0

        stream_cmd = lib.types.stream_cmd(lib.types.stream_mode.start_cont)
        stream_cmd.stream_now = (len(self.channels) == 1)
        stream_cmd.time_spec = lib.types.time_spec(self.rx.get_time_now().get_real_secs() + 0.03)
    
        streamer.issue_stream_cmd(stream_cmd)
        samps = np.array([], dtype=np.complex64)
    
        while recv_samps < num_samps:
            samps = streamer.recv(recv_buffer, metadata)

            if metadata.error_code != lib.types.rx_metadata_error_code.none:
                print(metadata.strerror())
                stream_cmd = lib.types.stream_cmd(lib.types.stream_mode.stop_cont)
                streamer.issue_stream_cmd(stream_cmd)
                while samps:
                    samps = streamer.recv(recv_buffer, metadata)
                streamer = None
                recv_buffer= None
                return None
            if samps:
                real_samps = min(num_samps - recv_samps, samps)
                mresult[:, recv_samps:recv_samps + real_samps] = recv_buffer[:, 0:real_samps]
                recv_samps += real_samps

        stream_cmd = lib.types.stream_cmd(lib.types.stream_mode.stop_cont)
        streamer.issue_stream_cmd(stream_cmd)

        while samps:
            samps = streamer.recv(recv_buffer, metadata)
        
        streamer = None
        metadata = None
        recv_buffer=None
        return mresult

class particleFilter:
    
    def __init__(self,num_particles,num_states,initial_gauss,gauss_conditions,gauss_vars,uniform_conditions):

        # IF initial gauss is true then uniform_conditions is None and vice versa
        # gauss_conditions = states x 1 --> [x;vx;y;vy;z;vz
        # gauss_var        = states x 1 variances
        # uniform_conditions = states x 2 --> [ [minimums];[maximums] ] 
        self.num_particles = num_particles
        self.weights = np.ones(num_particles) / num_particles
        self.state = np.empty((num_states,1))
        self.num_states = num_states

        if initial_gauss:
            self.x_initial  = gauss_conditions[0]
            self.vx_initial = gauss_conditions[1] 
            self.y_initial  = gauss_conditions[2]
            self.vy_initial = gauss_conditions[3]
            self.z_initial  = gauss_conditions[4]
            self.vz_initial = gauss_conditions[5] 

            self.x_var  = gauss_vars[0]
            self.vx_var = gauss_vars[1]
            self.y_var  = gauss_vars[2]  
            self.vy_var = gauss_vars[3]
            self.z_var  = gauss_vars[4]
            self.vz_var = gauss_vars[5]

            self.particles = self.get_gaussian_particles()
        else:
            self.x_range  = np.array((uniform_conditions[0,0],uniform_conditions[0,1]))
            self.vx_range = np.array((uniform_conditions[1,0],uniform_conditions[1,1]))
            self.y_range  = np.array((uniform_conditions[2,0],uniform_conditions[2,1]))
            self.vy_range = np.array((uniform_conditions[3,0],uniform_conditions[3,1]))
            self.z_range  = np.array((uniform_conditions[4,0],uniform_conditions[4,1]))
            self.vz_range = np.array((uniform_conditions[5,0],uniform_conditions[5,1]))
            
            self.particles = self.get_uniform_particles()

    def get_gaussian_particles(self):
        particles = np.empty((self.num_particles,self.num_states))  
        particles[:, 0] = self.x_initial  + np.random.randn(self.num_particles) * np.sqrt(self.x_var)
        particles[:, 1] = self.vx_initial + np.random.randn(self.num_particles) * np.sqrt(self.vx_var)
        particles[:, 2] = self.y_initial  + np.random.randn(self.num_particles) * np.sqrt(self.y_var)
        particles[:, 3] = self.vy_initial + np.random.randn(self.num_particles) * np.sqrt(self.vy_var)
        particles[:, 4] = self.z_initial  + np.random.randn(self.num_particles) * np.sqrt(self.z_var)
        particles[:, 5] = self.vz_initial + np.random.randn(self.num_particles) * np.sqrt(self.vz_var)

        return particles
    
    def get_uniform_particles(self):
        particles = np.empty((self.num_particles,self.num_states)) 
        particles[:,0] = np.random.uniform(self.x_range[0], self.x_range[1], size=self.num_particles)
        particles[:,1] = np.random.uniform(self.vx_range[0],self.vx_range[1],size=self.num_particles)
        particles[:,2] = np.random.uniform(self.y_range[0], self.y_range[1], size=self.num_particles)
        particles[:,3] = np.random.uniform(self.vy_range[0],self.vy_range[1],size=self.num_particles)
        particles[:,4] = np.random.uniform(self.z_range[0], self.z_range[1], size=self.num_particles)
        particles[:,5] = np.random.uniform(self.vz_range[0],self.vz_range[1],size=self.num_particles)

        return particles

    def predict(self,v,dt):
        # v is the state model variances --> states x 1

        self.particles[:,0] += self.particles[:,1]*dt + np.random.randn(self.num_particles) * v[0]
        self.particles[:,1] += np.random.randn(self.num_particles) * v[1]
        
        self.particles[:,2] += self.particles[:,3]*dt + np.random.randn(self.num_particles) * v[2]
        self.particles[:,3] += np.random.randn(self.num_particles) * v[3]
        
        self.particles[:,4] += self.particles[:,5]*dt + np.random.randn(self.num_particles) * v[4]
        self.particles[:,5] += np.random.randn(self.num_particles) * v[5]
        
        return self.particles

    def equation(self,counter,x, y, z, vx, vy, vz):
        term=0
        if counter==0:
            term1 = math.sqrt(x ** 2 + y ** 2 + z ** 2) + 2011.81895829905 * math.sqrt(
            0.594310428984252 * (0.000644769414490612 * x + 1) ** 2 + (
                        0.000497062618818086 * y - 1) ** 2 + 0.000260861303903714 * (
                        0.0307755818986503 * z - 1) ** 2) - 2540.24344808082
            term=term1
        elif counter==1:
            term2 = 2011.81895829905 * math.sqrt(0.594310428984252 * (0.000644769414490612 * x + 1) ** 2 + (
                    0.000497062618818086 * y - 1) ** 2 + 0.000260861303903714 * (
                                                         0.0307755818986503 * z - 1) ** 2) + 109.170854107763 * math.sqrt(
            0.0824558573804172 * (0.0318994015848255 * x + 1) ** 2 + (
                        0.00915995398380684 * y + 1) ** 2 + 0.000754632219642878 * (
                        0.333446082933689 * z - 1) ** 2) - 2609.16887150732
            term=term2
        elif counter==2:
            term3 = -0.000905280245157719 * (vx * (x + 1550.94205389695) + vy * (y - 2011.81895829905) + vz * (
                    z - 32.4932930039531)) / math.sqrt(0.594310428984252 * (0.000644769414490612 * x + 1) ** 2 + (
                    0.000497062618818086 * y - 1) ** 2 + 0.000260861303903714 * (
                                                                   0.0307755818986503 * z - 1) ** 2) - 1.82125995978191 * (
                            vx * x + vy * y + vz * z) / math.sqrt(x ** 2 + y ** 2 + z ** 2)
            term=term3
        else:
            term4 = -0.0166826574241522 * (
                    vx * (x + 31.3485504529245) + vy * (y + 109.170854107763) + vz * (z - 2.9989855967175)) / math.sqrt(
            0.0824558573804172 * (0.0318994015848255 * x + 1) ** 2 + (
                        0.00915995398380684 * y + 1) ** 2 + 0.000754632219642878 * (
                        0.333446082933689 * z - 1) ** 2) - 0.000905280245157719 * (
                            vx * (x + 1550.94205389695) + vy * (y - 2011.81895829905) + vz * (
                                z - 32.4932930039531)) / math.sqrt(
            0.594310428984252 * (0.000644769414490612 * x + 1) ** 2 + (
                        0.000497062618818086 * y - 1) ** 2 + 0.000260861303903714 * (0.0307755818986503 * z - 1) ** 2)
            term=term4

        return term

    def equation2(self, counter, x, y, z, vx, vy, vz, tx_coords, rx1_coords, rx2_coords): # add to the jetson implementetion ***
        tx_x, tx_y, tx_z = tx_coords
        rx1_x, rx1_y, rx1_z = rx1_coords
        rx2_x, rx2_y, rx2_z = rx2_coords

        term = 0
        if counter == 0:
            term1 = math.sqrt(x ** 2 + y ** 2 + z ** 2) + math.sqrt(
                (x - rx1_x) ** 2 + (y - rx1_y) ** 2 + (z - rx1_z) ** 2) - 2540.24344808082
            term = term1
        elif counter == 1:
            term2 = math.sqrt((x - rx1_x) ** 2 + (y - rx1_y) ** 2 + (z - rx1_z) ** 2) + \
                    math.sqrt((x - rx2_x) ** 2 + (y - rx2_y) ** 2 + (z - rx2_z) ** 2) - 2609.16887150732
            term = term2
        elif counter == 2:
            term3 = -0.000905280245157719 * (
                    vx * (x - rx1_x) + vy * (y - rx1_y) + vz * (z - rx1_z)) / math.sqrt(
                (x - rx1_x) ** 2 + (y - rx1_y) ** 2 + (z - rx1_z) ** 2) - 1.82125995978191 * (
                            vx * x + vy * y + vz * z) / math.sqrt(x ** 2 + y ** 2 + z ** 2)
            term = term3
        else:
            term4 = -0.0166826574241522 * (
                    vx * (x - rx2_x) + vy * (y - rx2_y) + vz * (z - rx2_z)) / math.sqrt(
                (x - rx2_x) ** 2 + (y - rx2_y) ** 2 + (z - rx2_z) ** 2) - 0.000905280245157719 * (
                            vx * (x - rx1_x) + vy * (y - rx1_y) + vz * (z - rx1_z)) / math.sqrt(
                (x - rx1_x) ** 2 + (y - rx1_y) ** 2 + (z - rx1_z) ** 2)
            term = term4

        return term

    def update(self,z_s,R,H):


        # H contains measurement equations
        # R is 4x4 [r1 0 0 0; 0 fd1 0 0; 0 0 r2 0; 0 0 fd2] variances
        # z_s --> 4x1, is  the sensor measurement [r1;fd1;r2;fd2]
        H_sympy = [sympy.sympify(expr) for expr in H]
        z_pre = np.empty((self.num_particles,len(H)))
        zpre = np.empty((self.num_particles, len(H)))

        sensor_stds = np.empty( (1,len(H) ))
        print(sensor_stds.ndim)
        x,vx,y,vy,z,vz = sympy.symbols("x vx y vy z vz")


        
        for i in range(self.num_particles):
            m_x  = self.particles[i,0]
            m_vx = self.particles[i,1]
            m_y  = self.particles[i,2]
            m_vy = self.particles[i,3]
            m_z  = self.particles[i,4]
            m_vz = self.particles[i,5]
            for j in range(len(H)):
                #z_pre[i,j] = H[j].evalf(subs={x:m_x,vx:m_vx,y:m_y,vy:m_vy,z:m_z,vz:m_vz}) # previous correct one
                zpre[i,j] = self.equation(j,m_x,m_y,m_z,m_vx,m_vy,m_vz)
                #z_pre[i, j] = torch.tensor([float(H[j].evalf(subs={x: m_x.item(), vx: m_vx.item(), y: m_y.item(), vy: m_vy.item(), z: m_z.item(),vz: m_vz.item()}))])

                #z_pre[i,j] = H_sympy[j].evalf(subs={x:m_x,vx:m_vx,y:m_y,vy:m_vy,z:m_z,vz:m_vz})

                #f = aesara_function([x, vx, y, vy, z, vz], H[j])
                #z_pre[i, j] = f(m_x, m_vx, m_y, m_vy, m_z, m_vz)
                sensor_stds[:,j] = np.sqrt(R[j,j])
        
        for ii in range(self.num_particles):
            for jj in range(len(z_pre[0])):
                # print(scipy.stats.norm(z_pre[ii,jj],sensor_stds[:,jj]).pdf(z_s[jj]))
                
                #self.weights[ii] *= scipy.stats.norm(z_pre[ii,jj],sensor_stds[:,jj]).pdf(z_s[jj]) #previous correct
                self.weights[ii] *= scipy.stats.norm(zpre[ii, jj], sensor_stds[:, jj]).pdf(z_s[jj])
                 
        
        self.weights += 1.e-300
        self.weights /= sum(self.weights)
        return self.particles,self.weights

    def update2(self, z_s, R, H,txcoords,rx1coords,rx2coords): # add to the jetson implementation ******

        # H contains measurement equations
        # R is 4x4 [r1 0 0 0; 0 fd1 0 0; 0 0 r2 0; 0 0 fd2] variances
        # z_s --> 4x1, is  the sensor measurement [r1;fd1;r2;fd2]
        H_sympy = [sympy.sympify(expr) for expr in H]
        z_pre = np.empty((self.num_particles, len(H)))
        zpre = np.empty((self.num_particles, len(H)))

        sensor_stds = np.empty((1, len(H)))
        print(sensor_stds.ndim)
        x, vx, y, vy, z, vz = sympy.symbols("x vx y vy z vz")

        for i in range(self.num_particles):
            m_x = self.particles[i, 0]
            m_vx = self.particles[i, 1]
            m_y = self.particles[i, 2]
            m_vy = self.particles[i, 3]
            m_z = self.particles[i, 4]
            m_vz = self.particles[i, 5]
            for j in range(len(H)):
                # z_pre[i,j] = H[j].evalf(subs={x:m_x,vx:m_vx,y:m_y,vy:m_vy,z:m_z,vz:m_vz}) # previous correct one
                zpre[i, j] = self.equation2(j, m_x, m_y, m_z, m_vx, m_vy, m_vz,txcoords,rx1coords,rx2coords)
                # z_pre[i, j] = torch.tensor([float(H[j].evalf(subs={x: m_x.item(), vx: m_vx.item(), y: m_y.item(), vy: m_vy.item(), z: m_z.item(),vz: m_vz.item()}))])

                # z_pre[i,j] = H_sympy[j].evalf(subs={x:m_x,vx:m_vx,y:m_y,vy:m_vy,z:m_z,vz:m_vz})

                # f = aesara_function([x, vx, y, vy, z, vz], H[j])
                # z_pre[i, j] = f(m_x, m_vx, m_y, m_vy, m_z, m_vz)
                sensor_stds[:, j] = np.sqrt(R[j, j])

        for ii in range(self.num_particles):
            for jj in range(len(z_pre[0])):
                # print(scipy.stats.norm(z_pre[ii,jj],sensor_stds[:,jj]).pdf(z_s[jj]))

                # self.weights[ii] *= scipy.stats.norm(z_pre[ii,jj],sensor_stds[:,jj]).pdf(z_s[jj]) #previous correct
                self.weights[ii] *= scipy.stats.norm(zpre[ii, jj], sensor_stds[:, jj]).pdf(z_s[jj])

        self.weights += 1.e-300
        self.weights /= sum(self.weights)
        return self.particles, self.weights

    def resampleResidual(self):
        w = self.weights
        indx = np.empty( (1,len(w)),dtype=int)
        M = len(w)
        Ns = np.floor(M*w)
        R = np.sum(Ns)
        M_rdn = M - R
        Ws = (M*w - np.floor(M * w) ) / M_rdn
        i = 0
        for j in range(M):
            for k in range(int(Ns[j])):
                indx[:,i] = j
                i += 1
        Q = np.cumsum(Ws)
        Q[M-1] = 1

        while i< M:
            sampl = np.random.uniform(0,1,size=1)
            j = 1

            while Q[j] < sampl:
                j+=1
            indx[:,i] = j
            i +=1
        
        return indx

    def neff(self):
        return (1 / np.sum(self.weights**2) )
    
    def estimate(self):
         self.state[0] = np.sum( self.particles[:,0] * self.weights )
         self.state[1] = np.sum( self.particles[:,1] * self.weights )
         self.state[2] = np.sum( self.particles[:,2] * self.weights )
         self.state[3] = np.sum( self.particles[:,3] * self.weights )
         self.state[4] = np.sum( self.particles[:,4] * self.weights )
         self.state[5] = np.sum( self.particles[:,5] * self.weights )

         return self.state

class droneGrTruth:
    def __init__(self,csvfile_path,origin_lat,origin_lon,origin_alt):
        
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.origin_alt = origin_alt #the altitude i have in phd filter
        
        
        counter = 0
        lat = []
        lon = []
        alt = []
        t = []
        ft2meter = 0.3048

        with open(csvfile_path,'r') as file:
            reader = csv.reader(file,delimiter=';')
            for row in reader:
                if counter ==0:
                    counter +=1
                else:
                    lat.append(row[2])
                    lon.append(row[3])
                    alt.append(row[5])           
                    t.append(row[1])   
    
        self.trg_lat = np.array(lat,dtype=float) # here the latitude i get from the drone
        self.trg_lon = np.array(lon,dtype=float) # here the lon i get from the drone
        self.trg_alt = np.array(alt,dtype=float) * ft2meter # # here the latitude i get from the drone
        self.t = np.array(t,dtype=float) 

    def trgXYZ(self):
        trg_pos = pm.geodetic2enu(self.trg_lat,self.trg_lon,self.trg_alt,self.origin_lat,self.origin_lon,self.origin_alt)
        self.trg_x = trg_pos[0]
        self.trg_y = trg_pos[1]
        self.trg_z = trg_pos[2]

        return self.trg_x, self.trg_y, self.trg_z

    def ObjXYZ(self,obj_lat,obj_lon,obj_alt):
        obj_pos = pm.geodetic2enu(obj_lat,obj_lon,obj_alt,self.origin_lat,self.origin_lon,self.origin_alt)
        obj_x = obj_pos[0]
        obj_y = obj_pos[1]
        obj_z = obj_pos[2]

        return obj_x, obj_y, obj_z
