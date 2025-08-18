
import numpy as np

from code.datatypes import ImuIndex
from code.calib_params import CalibParams, AccelVarStaticDetectorParams, GyrThresholdStaticDetectorParams

class AccelVarStaticDetector:
    """
    Static detector using information about the variance of accelerometer readings
    Inspired from 
    D. Tedaldi, A. Pretto and E. Menegatti, "A Robust and Easy to Implement Method for IMU Calibration without External Equipments"
    """
    def __init__(self):
        self._imutk_sd_params: AccelVarStaticDetectorParams = None
        
        # Internal state
        self._imu_freq: float = None
        # Linear acceleration variance norm when stationary
        self._static_acc_var_norm: float = None
        # Acceleration variance threshold used for determining if it's stationary
        self._static_acc_th: float = None
        self._window_size: int = None
        self._half_window_size: int = None

    def set_calib_params(self, calib_params: CalibParams):
        self._imu_freq = calib_params.imu_freq
        self._imutk_sd_params = calib_params.accel_var_sd_params
        self._window_size = self._adjust_win_size(self._imu_freq * self._imutk_sd_params.window_duration_s)
        self._half_window_size = int(self._window_size / 2)

    def generate_standstill_flags(self, imu_data) -> np.ndarray[int]:
        self._static_acc_var_norm = self._compute_static_acc_variance(imu_data)
        self._static_acc_th = self._imutk_sd_params.acc_th_multiplier * self._static_acc_var_norm
        return self._find_standstill(imu_data)

    def _compute_static_acc_variance(self, imu_data) -> float:
        """
        Computes static acceleration variance norm based on initialization phase
        """
        static_N = int(self._imutk_sd_params.initial_duration_s * self._imu_freq)
        # Assume that first N samples are stationary
        static_accs = imu_data[:static_N+1, ImuIndex.AX:ImuIndex.AZ+1]
        static_accs_var = np.var(static_accs, axis=0, ddof=1, dtype=np.float64)
        return np.linalg.norm(static_accs_var)
    
    def _find_standstill(self, imu_data: np.ndarray) -> np.ndarray[int]:
        standstill = np.zeros(len(imu_data), dtype=int)
        n_samples = imu_data.shape[0]

        # Too little samples
        if self._window_size > n_samples:
            return standstill

        for i in range(self._half_window_size, n_samples):
            interval_st = max(i - self._half_window_size, 0)
            interval_ed = min(i + self._half_window_size, n_samples)
            
            accs_interval = imu_data[interval_st:interval_ed+1, ImuIndex.AX:ImuIndex.AZ+1]
            accs_interval_var = np.var(accs_interval, axis=0, ddof=1, dtype=np.float64) 
            
            standstill[i] = 1 if (np.linalg.norm(accs_interval_var) < self._static_acc_th) else 0
            
        return standstill

    def _adjust_win_size(self, win_size: int) -> int: 
        """
        Adjust window size to a sensible number
        """
        min_window_size = int(self._imu_freq * self._imutk_sd_params.min_window_duration_s)
        adj_win_size = max(win_size, min_window_size)
        if adj_win_size % 2:
            adj_win_size += 1
        return adj_win_size

class GyrThresholdStaticDetector:
    """
    Original static detector from the paper
    A. Mikov, S. Reginya and A. Moschevikin, "In-situ Gyroscope Calibration Based on Accelerometer Data"
    """
    def __init__(self):
        self._gyr_thr_sd_params: GyrThresholdStaticDetectorParams = None

        # Internal State
        self._imu_freq = None
        self._standstill_margin: int = None

    def set_calib_params(self, calib_params: CalibParams):
        self._gyr_thr_sd_params = calib_params.gyr_thr_sd_params
        self._imu_freq = calib_params.imu_freq
        self._standstill_margin: int = int(self._gyr_thr_sd_params.min_standstill_duration * self._imu_freq)

    def generate_standstill_flags(self, imu_data) -> np.ndarray[int]:
        standstill = np.zeros(len(imu_data))
        counter_after_motion = self._standstill_margin
        # generate standstill flags
        for i, m in enumerate(imu_data):
            if np.linalg.norm(m[ImuIndex.WX:ImuIndex.WZ+1]) < self._gyr_thr_sd_params.standstill_gyr_threshold and \
                np.linalg.norm(m[ImuIndex.AX:ImuIndex.AZ+1]) < self._gyr_thr_sd_params.standstill_acc_norm_threshold:
                counter_after_motion += 1
                if counter_after_motion > self._standstill_margin:
                    standstill[i] = 1
            else:
                standstill[i] = 0
                standstill[i-self._standstill_margin:i] = 0
                counter_after_motion = 0

        return standstill
