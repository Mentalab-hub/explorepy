import numpy as np

from explorepy.filters import ExGFilter
from explorepy.stream_processor import StreamProcessor


N_CHAN = 4


def _sine(freq, s_rate, seconds=4):
    t = np.arange(int(seconds * s_rate)) / s_rate
    return np.tile(np.sin(2 * np.pi * freq * t), (N_CHAN, 1))


def test_rebuild_filters_uses_new_sampling_rate():
    sp = StreamProcessor()
    sp.filters = [ExGFilter(cutoff_freq=50, filter_type='notch', s_rate=250, n_chan=N_CHAN),
                  ExGFilter(cutoff_freq=(1, 40), filter_type='bandpass', s_rate=250, n_chan=N_CHAN)]

    sp.rebuild_filters(500)

    assert [(f.filter_type, f.cutoff_freq, f.s_rate) for f in sp.filters] == \
        [('notch', 50, 500.0), ('bandpass', (1, 40), 500.0)]
    assert all(f.filter_param['zi'].shape[0] == N_CHAN for f in sp.filters)

    # the notch removes 50 Hz at the new rate (a filter left at 250 Hz would notch 100 Hz instead)
    data = _sine(50, 500)
    out = sp.filters[0].apply(data)
    tail = slice(500, None)
    assert np.std(out[:, tail]) < 0.05 * np.std(data[:, tail])


def test_rebuild_filters_without_filters():
    sp = StreamProcessor()
    sp.rebuild_filters(500)
    assert sp.filters == []
