from arduino_comm import ArduinoComm, Step

comm = ArduinoComm(115200, None, exclude_ports=["/dev/ttyACM0"])  # None = find the port automatically

try:
    comm.Forward(20)
    comm.Right(90)
    comm.Forward(10)

finally:
    comm.Stop()
    comm.Cleanup()
