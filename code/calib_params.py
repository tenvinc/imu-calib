class CalibParams:
    def __init__(self):
        # read delimiter
        self.input_delimiter: str = ' '
        self.gravity_norm: float = 9.81

        self.imu_freq: int = 100
        self.standstill_accel_threshold: float = 0.13
        # Duration of standstill must exceed this value to be considered
        self.min_standstill_duration: float = 0.6 # seconds
        self.min_standstill_cnt: int = int(self.min_standstill_duration * self.imu_freq)
        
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
        
    @property
    def motion_segment_min_len(self):
        return int(self._motion_segment_min_dur * self.imu_freq)

    @property
    def motion_segment_max_len(self):
        return int(self._motion_segment_max_dur * self.imu_freq)
