import numpy as np
import argparse
import time
from enum import IntEnum

from code.helpers import *
from code.cost_functions import *
from code.utilities import *
from code.calib_params import CalibParams
from code.datatypes import ImuIndex, GyrParams, ImuSegmentMap


np.set_printoptions(edgeitems=30, linewidth=1000, formatter={'float': '{: 0.4f}'.format})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Run calibration on real data from IMU.')
    parser.add_argument('--sampling_frequency', help = 'Sampling frequency for logfile.', 
        required = True, type = int)
    parser.add_argument('--file', help = 'Path to file with data from IMU.',
        required = True, type = str)
    
    args = parser.parse_args()
    
    # TODO: read params from yaml file
    calib_params = CalibParams()

    dt = 1 / args.sampling_frequency
    datafile = args.file

    # read file with ax, ay, az, wx, wy, wz measurements from IMU
    imu_data = np.genfromtxt(datafile, delimiter=calib_params.input_delimiter)
    standstill = generate_standstill_flags(imu_data, calib_params)

    segment_map = ImuSegmentMap(standstill)
    
    plot_imu_data_and_standstill(imu_data, standstill)

    accs, angs = imu_data[:,ImuIndex.AX:ImuIndex.AZ+1], imu_data[:,ImuIndex.WX:ImuIndex.WZ+1]

    # find accelerometer calibration parameters and calibrate accel measurements
    theta_found_acc = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    time_start = time.time()
    theta_found_acc = find_calib_params_acc(True, residual_acc, theta_found_acc, accs, standstill > 0, calib_params)
    time_end = time.time()

    print("ACC calibration done in: ", time_end - time_start, "seconds")
    print("[ S_X     S_Y     S_Z     NO_X    NO_Y    NO_Z    B_X     B_Y     B_Z   ]")
    print(theta_found_acc)
    accs_calibrated = calibrate_accelerometer(accs, theta_found_acc)
    plot_accelerations_3d(accs, accs_calibrated, standstill > 0)
    plot_accelerations_before_and_after(accs, accs_calibrated)
    
    # filter useful motion segments
    good_motion_segments = filter_good_motion_segments(segment_map, segment_map.motion_segments, calib_params)
    print(f"Filtered {len(good_motion_segments)} vs Original {len(segment_map.motion_segments)}")

    # find gyroscope calibration parameters
    theta_found_gyr = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    theta_found_gyr[GyrParams.BX:GyrParams.BZ+1] = np.mean(angs[0:calib_params.bias_compute_sample_size,:], axis=0)

    residualSum = lambda: np.sum(np.rad2deg(residual_gyr(theta_found_gyr, 
             angs, 
             accs_calibrated,
             good_motion_segments,
             segment_map, dt))**2)

    print("Gyroscope residuals before calibration: ", residualSum())
    time_start = time.time()
    theta_found_gyr = find_calib_params_gyr(True, residual_gyr, theta_found_gyr, 
        angs, accs_calibrated, good_motion_segments, segment_map, dt, calib_params)
    time_end = time.time()
    print("GYR calibration done in: ", time_end - time_start, "seconds")
    print("[ S_X     S_Y     S_Z     NO_X    NO_Y    NO_Z    B_X     B_Y     B_Z     E_X     E_Y     E_Z  ]")
    print(theta_found_gyr)
    print("Gyroscope residuals after calibration: ", residualSum())
    
    total_motion_time = sum((segment.size / calib_params.imu_freq) for segment in good_motion_segments)
    print(f"Total motion duration: {total_motion_time:.2f}s")
    print("Gyroscope residuals after calibration (/s): ", residualSum() / total_motion_time)
