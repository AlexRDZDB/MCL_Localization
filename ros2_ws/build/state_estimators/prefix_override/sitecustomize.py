import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/alejandro-rodriguez/Desktop/TE3003B/Modulo3-Ceron/MCL_Localiazation/ros2_ws/install/state_estimators'
