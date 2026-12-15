# -*- coding: utf-8 -*-
"""A module for bluetooth connection"""
import logging
import threading
import time
from collections import deque

import serial
from serial.tools import list_ports

from explorepy._exceptions import DeviceNotFoundError


logger = logging.getLogger(__name__)

# ports opened by SerialStream in this process; probing them would stop a running stream
_ports_in_use = set()
_ports_in_use_lock = threading.Lock()


class SerialStream:
    """ Responsible for Connecting and reconnecting explore devices via usb interface"""
    def __init__(self, device_name):
        """Initialize Bluetooth connection
        """
        self.is_connected = False
        self.block_read_size = 2048
        self.device_name = device_name
        self.comm_manager = None
        self.device_manager = None
        self.usb_stop_flag = threading.Event()
        self.copy_buffer = deque()
        self.reader_thread = None
        self.lock = threading.Lock()

    def read_serial_in_chunks(self):
        """Reads data in fixed-size chunks from the serial port until stopped."""
        while not self.usb_stop_flag.is_set():
            try:
                data = self.comm_manager.read(self.block_read_size)
                if data is not None:
                    self.copy_buffer.extend(data)
            except Exception as e:
                logger.debug('Got Exception in USB read method: {}'.format(e))
        logger.debug('Stopping USB data retrieval thread')

    def connect(self):
        """Connect to the device and return the socket

        Returns:
            socket (bluetooth.socket)
        """
        fletcher = b'\xaf\xbe\xad\xde'
        for _ in range(5):
            try:
                port = get_correct_com_port(self.device_name)
                # exclusive: another process probing this port must not interrupt the stream (POSIX only)
                self.comm_manager = serial.Serial(port=port, baudrate=115200, timeout=0.5, exclusive=True)
                with _ports_in_use_lock:
                    _ports_in_use.add(port)

                # stop stream
                cmd = b'\xE5' * 10 + fletcher
                self.comm_manager.write(cmd)
                time.sleep(1)
                self.comm_manager.readall()

                self.reader_thread = threading.Thread(
                    target=self.read_serial_in_chunks,
                    daemon=True
                )
                self.reader_thread.start()
                # start stream
                cmd = b'\xE4' * 10 + fletcher
                self.comm_manager.write(cmd)

                self.is_connected = True
                return 0
            except PermissionError:
                # do nothing here as this comes from posix
                pass
            except serial.serialutil.SerialException:
                raise serial.serialutil.SerialException('Permission error on USB port access. Please set the permission'
                                                        ' temporarily via the terminal to allow port access:\n\nchmod 7'
                                                        '77 <port_name>\n\nAlternatively, set up a udev rule following '
                                                        'the ExplorePy documentation:\n\nhttps://explorepy.readthedocs.'
                                                        'io/en/latest/installation.html#set-up-usb-streaming-in-linux')
                logger.info(
                    "Permission denied on serial port access, please run this command via"
                    "terminal: sudo chmod 777 {}".format(port)
                )
            except Exception as error:
                self.is_connected = False
                logger.info(
                    "Got an exception while connecting to the device: {} of type: {}".format(error, type(error))
                )
                logger.debug('trying to connect again as tty port is not visible yet')
                logger.warning("Could not connect; Retrying in 2s...")
                time.sleep(2)

        self.is_connected = False
        raise DeviceNotFoundError(
            "Could not find the device! Please turn on the device, wait a few seconds and connect to"
            "serial port before starting ExplorePy"
        )

    def reconnect(self):
        """Reconnect to the last connected device

        Generally speaking this is not necessary for USB stream, but we keep it as placeholder
        in case it is needed in future
        """
        raise NotImplementedError

    def disconnect(self):
        """Disconnect from the device"""
        self.usb_stop_flag.set()
        self.reader_thread.join(timeout=2)
        self.is_connected = False
        self.comm_manager.cancel_read()
        self.comm_manager.close()
        with _ports_in_use_lock:
            _ports_in_use.discard(self.comm_manager.port)

    def read(self, n_bytes):
        """Read n_bytes from the socket

            Args:
                n_bytes (int): number of bytes to be read

            Returns:
                list of bytes
        """
        try:
            chunk = bytearray()
            for i in range(1000):
                if len(self.copy_buffer) < n_bytes:
                    time.sleep(0.001)
                else:
                    break
            while len(chunk) < n_bytes:
                chunk.append(self.copy_buffer.popleft())
            return chunk
        except Exception as error:
            logger.debug('Got error on read request: {}'.format(error))

    def send(self, data):
        """Send data to the device

        Args:
            data (bytearray): Data to be sent
        """
        with threading.Lock():
            self.comm_manager.write(data)


def get_correct_com_port(device_name):
    """ Returns correct COM/tty port for usb connection
    Args: device name: the name of the device to connect to
    """
    fletcher = b'\xaf\xbe\xad\xde'

    ports = list(list_ports.comports())
    for p in ports:
        if p.vid != 0x0483 or p.pid != 0x5740:
            continue
        with _ports_in_use_lock:
            if p.device in _ports_in_use:
                # already streaming in this process, sending the stop command would interrupt it
                continue
        try:
            serial_port = serial.Serial(port=p.device, baudrate=115200, timeout=2, exclusive=True)
        except serial.serialutil.SerialException as error:
            # held exclusively by another process (e.g. another Explore Desktop instance)
            logger.debug('Skipping busy port {}: {}'.format(p.device, error))
            continue
        try:
            # stop stream
            cmd = b'\xE5' * 10 + fletcher
            serial_port.write(cmd)
            time.sleep(.1)
            # read all the stream data
            serial_port.readall()

            get_name_cmd = b'\xC6' * 10 + fletcher
            serial_port.write(get_name_cmd)
            data = serial_port.read(24)
        finally:
            serial_port.close()
        if len(data) == 0:
            # incompatible explore device, continue connection
            logger.error('got data as zero while trying to read device name')
            return p.device
        name = data.decode('utf-8', errors='ignore')
        if device_name in name:
            return p.device
    raise DeviceNotFoundError()
