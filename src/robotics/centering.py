from arduino_comm import ArduinoComm, Step

comm = ArduinoComm(115200, "/dev/ttyUSB0")

try:
    comm.Forward(20)
    comm.Right(90)
    comm.Forward(10)

finally:
    comm.Stop()
    comm.Cleanup()
