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


    def __str__(self):
        return f"CalibParams: \n"\
            f"imu_frequency: {self.imu_freq}\n" \
            f"standstill_accel_threshold: {self.standstill_accel_threshold}\n" \
            f"min_standstill_duration"