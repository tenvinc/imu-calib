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
    parser = argparse.ArgumentParser(description = 'Evaluate calibrated params on IMU data')
    parser.add_argument('--sampling_frequency', help = 'Sampling frequency for logfile.', 
        required = True, type = int)
    parser.add_argument('--file', help = 'Path to file with data from IMU.',
        required = True, type = str)
    args = parser.parse_args()

    dt = 1 / args.sampling_frequency
    datafile = args.file

    calib_params = CalibParams()

    # read file with ax, ay, az, wx, wy, wz measurements from IMU
    imu_data = np.genfromtxt(datafile, delimiter=calib_params.input_delimiter)
    standstill = generate_standstill_flags(imu_data, calib_params)

    segment_map = ImuSegmentMap(standstill)
    
    plot_imu_data_and_standstill(imu_data, standstill)

    accs, angs = imu_data[:,ImuIndex.AX:ImuIndex.AZ+1], imu_data[:,ImuIndex.WX:ImuIndex.WZ+1]
    
    # Put in your parameters here
    theta_found_acc = np.array([
        -0.0026, -0.0039, -0.0006, -0.0002,  0.0014,  0.0015,  0.1438, -0.1673,  0.1102
    ]) 
    theta_found_gyr = np.array([
       -0.0030, -0.0023,  0.0011,  0.0039,  0.0007, -0.0049,  0.0079, -0.0131, -0.0016,  0.0027, -0.0016,  0.0021
    ])
    
    # Calculate acceleration residual
    residual_sum = residual_acc(theta_found_acc, accs, standstill > 0, calib_params.gravity_norm, least_squares=True) 
    num_standstill_samples = residual_sum.shape[0] / 3
    acc_residual_sum = residual_sum @ residual_sum
    print(f"Total ACC residuals: {acc_residual_sum}")
    avg_acc_residual_sum = acc_residual_sum / num_standstill_samples
    print(f"ACC residuals per standstill sample: {avg_acc_residual_sum}")
    accs_calibrated = calibrate_accelerometer(accs, theta_found_acc)
    plot_accelerations_3d(accs, accs_calibrated, standstill > 0)
    plot_accelerations_before_and_after(accs, accs_calibrated)
    
    # filter useful motion segments
    good_motion_segments = filter_good_motion_segments(segment_map, segment_map.motion_segments, calib_params)
    print(f"Filtered {len(good_motion_segments)} vs Original {len(segment_map.motion_segments)}")

    residualSum = lambda: np.sum(np.rad2deg(residual_gyr(theta_found_gyr, 
             angs, 
             accs_calibrated,
             good_motion_segments,
             segment_map, dt))**2)
    gyr_residual_after_calib = residualSum()
    print("Gyro residuals (deg^2): ", gyr_residual_after_calib)
    print("Gyroscope residuals per motion(deg^2): ", gyr_residual_after_calib / len(good_motion_segments))