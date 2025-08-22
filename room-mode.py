# -*- coding: utf-8 -*-
"""
Created on Fri Aug 22 15:51:54 2025

@author: maxbu
"""

import matplotlib
matplotlib.use('QtAgg') # Set the backend BEFORE importing pyplot

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from matplotlib.widgets import SpanSelector


AUDIO_FILE_PATH = 'clap1.wav' 

try:
    sample_rate, audio_data = wavfile.read(AUDIO_FILE_PATH)
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)
    audio_data = audio_data / np.max(np.abs(audio_data))
    
    time_axis = np.arange(len(audio_data)) / sample_rate
    
    print(f"loaded '{AUDIO_FILE_PATH}'")

except FileNotFoundError:
    print(f"file '{AUDIO_FILE_PATH}' not found.")
    exit()


#plots
fig = plt.figure(figsize=(12, 8))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.5])
ax_waveform = fig.add_subplot(gs[0])
ax_fft = fig.add_subplot(gs[1])
ax_spectrogram = fig.add_subplot(gs[2])
plt.subplots_adjust(hspace=0.5, top=0.95, bottom=0.05)

#audio Waveform
ax_waveform.plot(time_axis, audio_data)
ax_waveform.set_title('Audio Waveform (Click and Drag to Select a Region)')
ax_waveform.set_xlabel('Time (s)')
ax_waveform.set_ylabel('Amplitude')
ax_waveform.set_xlim(0, time_axis[-1])
ax_waveform.grid(True)

#fft / spectrogram
fft_line, = ax_fft.plot([], [])
ax_fft.set_title('FFT of Selection')
ax_fft.set_xlabel('Frequency (Hz)')
ax_fft.set_ylabel('Magnitude (dB)')
ax_fft.set_xlim(20, 2000)
ax_fft.set_ylim(-60, 0)
ax_fft.grid(True)

dummy_times = np.array([0, 1])
dummy_freqs = np.array([0, 1])
dummy_Sxx = np.zeros((2, 2))
spectrogram_image = ax_spectrogram.pcolormesh(dummy_times, dummy_freqs, dummy_Sxx, shading='gouraud')
ax_spectrogram.set_title('Spectrogram of Selection')
ax_spectrogram.set_xlabel('Time (s)')
ax_spectrogram.set_ylabel('Frequency (Hz)')
ax_spectrogram.set_ylim(20, 2000)
fig.colorbar(spectrogram_image, ax=ax_spectrogram, label='Power (dB)')



def onselect(tmin, tmax):
    #interactive selection
    global spectrogram_image
    
    idx_min = int(tmin * sample_rate)
    idx_max = int(tmax * sample_rate)
    selected_audio = audio_data[idx_min:idx_max]

    if len(selected_audio) < 2:
        return

    #update fft plot
    fft_size = min(len(selected_audio), 4096)
    fft_window = selected_audio[:fft_size]
    
    fft_result = np.fft.rfft(fft_window, n=fft_size)
    fft_magnitude = np.abs(fft_result)
    fft_freqs = np.fft.rfftfreq(fft_size, d=1./sample_rate)

    db_magnitude = 20 * np.log10(np.maximum(fft_magnitude, 1e-10))
    db_magnitude -= np.max(db_magnitude) 

    fft_line.set_data(fft_freqs, db_magnitude)
    ax_fft.relim()
    ax_fft.autoscale_view()
    ax_fft.set_xlim(20, 2000)
    ax_fft.set_ylim(-60, 0)
    
    #update spectrogram plot
    nperseg = min(len(selected_audio), 256)
    noverlap = nperseg // 2
    
    frequencies, times, Sxx = signal.spectrogram(selected_audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    
    db_Sxx = 10 * np.log10(np.maximum(Sxx, 1e-10))
    
    #clear old visualisations
    ax_spectrogram.cla() 
    #redraw
    spectrogram_image = ax_spectrogram.pcolormesh(times, frequencies, db_Sxx, shading='gouraud', cmap='inferno')
    spectrogram_image.set_clim(np.max(db_Sxx) - 60, np.max(db_Sxx))
    #reset titles
    ax_spectrogram.set_title('Spectrogram of Selection')
    ax_spectrogram.set_xlabel('Time (s)')
    ax_spectrogram.set_ylabel('Frequency (Hz)')
    ax_spectrogram.set_ylim(20, 2000)

    fig.canvas.draw_idle()

#reigion selector
span =SpanSelector(
    ax_waveform,
    onselect,
    'horizontal',
    useblit=True,
    props=dict(alpha=0.3, facecolor='cyan'),
    interactive=True,
    drag_from_anywhere=True
)

plt.show(block=True)