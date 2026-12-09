# -*- coding: utf-8 -*-
"""Filter module"""
import copy
import logging

import numpy as np
from scipy import signal
from scipy.signal import (
    butter,
    iirfilter,
    iirnotch,
    lfilter,
    lfilter_zi
)

from explorepy.packet import Packet


logger = logging.getLogger(__name__)


@staticmethod
def bp_filter(exg, lf, hf, fs, btype='bandpass'):
    N = 5
    b, a = signal.butter(N, [lf, hf], btype=btype, fs=fs)
    return signal.filtfilt(b, a, exg, axis=1)


class ExGFilter:
    """Filter class for ExG signals"""
    def __init__(self, cutoff_freq, filter_type, s_rate, n_chan, order=5):
        """
        Args:
            cutoff_freq (Union[float, tuple]): cutoff frequency (frequencies) for the filter
            filter_type (str): Filter type ['lowpass', 'highpass', 'bandpass', 'notch', 'noch_imp']
            s_rate (Union[float, int]): sampling rate of the signal
            order (int): Filter order (default value: 5)
            n_chan (int): Number of channels
        """
        self.s_rate = float(s_rate)
        self.filter_type = filter_type
        self.filter_param = None
        self.cutoff_freq = cutoff_freq
        order = 2 if self.s_rate >= 1000 else order
        a, b, zi = self.get_filter_coeffs(cutoff_freq, filter_type, s_rate, n_chan, order)
        self.filter_param = {'a': a, 'b': b, 'zi': zi}
        self._init_state_from_data = False

    def reset(self):
        """Reset the filter state.

        The state is set again from the next sample that is filtered, as if the signal had been constant at that
        value. This drops whatever the filter still holds from earlier data (e.g. impedance mode) without the
        transient a zero state would give on signals with a DC offset.
        """
        self._init_state_from_data = True

    def get_filter_coeffs(self, cutoff, filter_type, sample_rate, n_channels, order):
        nyquist = sample_rate / 2.0
        if filter_type == "lowpass":
            return self.get_lowpass_coeffs(cutoff, nyquist, n_channels, order)
        elif filter_type == "highpass":
            return self.get_highpass_coeffs(cutoff, nyquist, n_channels, order)
        elif filter_type == "bandpass":
            return self.get_bandpass_coeffs(cutoff[0], cutoff[1], nyquist, n_channels, order)
        elif filter_type == "notch":
            return self.get_notch_coeffs(cutoff, nyquist, n_channels, order)
        elif filter_type == "notch_imp":
            return self.get_notch_coeffs(cutoff, nyquist, n_channels, order, imp_mode=True)
        else:
            raise ValueError('Unknown filter type: {}'.format(filter_type))

    @staticmethod
    def get_lowpass_coeffs(cutoff, nyquist, n_channels, order):
        hc_freq = cutoff / nyquist
        if hc_freq >= 1.0:
            logger.error("High cutoff frequency cannot be larger than or equal to the nyquist frequency. Setting"
                         " the high cutoff frequency to %.1f Hz!", nyquist - 1)
            hc_freq = (nyquist - 1) / nyquist

        b, a = butter(order, hc_freq, btype='lowpass')
        zi = np.zeros((n_channels, order))
        return a, b, zi

    @staticmethod
    def get_highpass_coeffs(cutoff, nyquist, n_channels, order):
        lc_freq = cutoff / nyquist
        if lc_freq <= 0.003:
            logger.warning('Transient band for low cutoff frequency is too narrow. Low cutoff frequency is set to'
                           ' %.2f Hz', 0.003 * nyquist)
            lc_freq = 0.003
        b, a = butter(order, lc_freq, btype='highpass')
        zi = np.zeros((n_channels, order))
        return a, b, zi

    @staticmethod
    def get_bandpass_coeffs(low, high, nyquist, n_channels, order):
        if low >= high:
            logger.error("High cutoff frequency must be larger than low cutoff frequency. Applying a bandpass "
                         "filter with [1, 40]Hz frequency band instead. ")
            # cutoff_freq = (1, 40)
            low = 1
            high = 40
        lc_freq = low / nyquist
        hc_freq = high / nyquist

        if lc_freq <= 0.003:
            logger.warning('Transient band for low cutoff frequency is too narrow. Low cutoff frequency is set to'
                           ' %.2f Hz', 0.003 * nyquist)
            lc_freq = 0.003

        if hc_freq >= 1.0:
            logger.error("High cutoff frequency cannot be larger than or equal to the nyquist frequency. Setting"
                         " the high cutoff frequency to %.1f Hz!", nyquist - 1)
            hc_freq = (nyquist - 1) / nyquist

        b, a = butter(order, [lc_freq, hc_freq], btype='band')
        zi = np.zeros((n_channels, order * 2))
        return a, b, zi

    @staticmethod
    def get_notch_coeffs(cutoff, nyquist, n_channels, order, quality=30, imp_mode=False):
        lc_freq = (cutoff - 2) / nyquist
        hc_freq = (cutoff + 2) / nyquist
        if imp_mode is True:
            b, a = iirfilter(5, [lc_freq, hc_freq], btype='bandstop', ftype='butter')
            zi = np.zeros((n_channels, 10))
        else:
            b, a = iirnotch(cutoff, quality, nyquist * 2)
            zi = np.zeros(shape=(n_channels, 2))
        return a, b, zi

    def get_cutoff_freq(self):
        return self.cutoff_freq

    def apply(self, input_data, in_place=True):
        """Apply filter

        Args:
            input_data (Union(explorepy.packet.EEG, np.ndarray)): ExG packet or raw data to be filtered
            in_place (bool): Whether apply filter in-place
        Returns:
            filtered packet or data array
        """
        if not in_place:
            temp_data = copy.deepcopy(input_data)
        else:
            temp_data = input_data
        if isinstance(temp_data, Packet):
            _, raw_data = temp_data.get_data(self.s_rate)
            filtered_data = self._apply_to_raw_data(raw_data=raw_data)
            temp_data.data = filtered_data
            return temp_data
        return self._apply_to_raw_data(raw_data=temp_data)

    def _apply_to_raw_data(self, raw_data):
        if len(raw_data.shape) < 2:
            raw_data = np.array(raw_data)[np.newaxis, :]
        if self._init_state_from_data and raw_data.shape[1] > 0:
            steady_state = lfilter_zi(self.filter_param['b'], self.filter_param['a'])
            self.filter_param['zi'] = steady_state[np.newaxis, :] * raw_data[:, :1]
            self._init_state_from_data = False
        filtered_data, self.filter_param['zi'] = lfilter(self.filter_param['b'],
                                                         self.filter_param['a'],
                                                         raw_data,
                                                         zi=self.filter_param['zi'])
        return filtered_data
