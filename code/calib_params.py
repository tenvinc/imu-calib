import math

class AccelVarStaticDetectorParams:
    def __init__(self):
        # Duration of initialization phase to calculate static acceleration variance norm
        self.initial_duration_s = 50.0
        # Multiplier factor for determining acceleration variance threshold
        self.acc_th_multiplier = 2
        # Window duration
        self.window_duration_s = 1.0
        # Minimum window duration
        self.min_window_duration_s = 0.11

class GyrThresholdStaticDetectorParams:
    def __init__(self):
        # Standstill parameters
        self.standstill_gyr_threshold: float = 0.13
        self.standstill_acc_norm_threshold: float = math.inf
        # Duration of standstill must exceed this value to be considered
        self.min_standstill_duration: float = 0.6 # seconds

class CalibParams:
    def __init__(self):
        # read delimiter
        self.input_delimiter: str = ','
        self.gravity_norm: float = 9.81

        self.imu_freq: int = 100

        self.bias_compute_sample_size: int = 100
        
        # optimization for accelerometer parameters
        self.acc_max_nfev = 25
        self.acc_x_scales =  [10., 10., 10., 10., 10., 10., 1., 1., 1.]
        self.acc_param_bounds_min = [-0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -1.1, -1.1, -1.1]
        self.acc_param_bounds_max = [0.11,   0.11,  0.11,  0.11,  0.11,  0.11,  1.1,  1.1,  1.1]
        
        # optimization for gyroscope parameters
        self.gyr_max_nfev = 50
        self.gyr_x_scales = [10., 10., 10., 10., 10., 10., 10., 10., 10., 10, 10, 10]
        self.gyr_param_bounds_min = [-0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11, -0.11]
        self.gyr_param_bounds_max = [0.11,   0.11,  0.11,  0.11,  0.11,  0.11,  0.11,  0.11,  0.11,  0.11,  0.11,  0.11]
        
        # preprocessing filter to choose good motion segments
        self._motion_segment_min_dur = 1.0
        self._motion_segment_max_dur = 5.0
        # Minimum required length of standstill segments before and after to be used during gyroscope calibration
        self._motion_standstill_req_dur = 0.2  # seconds
        
        self.accel_var_sd_params = AccelVarStaticDetectorParams()
        self.gyr_thr_sd_params = GyrThresholdStaticDetectorParams()
        
    @property
    def motion_segment_min_len(self):
        return int(self._motion_segment_min_dur * self.imu_freq)

    @property
    def motion_segment_max_len(self):
        return int(self._motion_segment_max_dur * self.imu_freq)
    
    @property
    def motion_standstill_req_len(self):
        return int(self._motion_standstill_req_dur * self.imu_freq)
