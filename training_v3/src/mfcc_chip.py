import numpy as np
import librosa
from scipy.fft import dct
SR=16000
N_FFT=512
HOP=256
N_MELS=128
N_MFCC=13
EPS=1e-10
def n_frames(n=SR): return 1+n//HOP
def mel_filterbank(): return librosa.filters.mel(sr=SR,n_fft=N_FFT,n_mels=N_MELS)
def hann_window(): return librosa.filters.get_window("hann",N_FFT,fftbins=True).astype(np.float32)
def dct_matrix(): return dct(np.eye(N_MELS),axis=0,norm="ortho")[:N_MFCC].astype(np.float32)
def mfcc(a):
    return librosa.feature.mfcc(y=a,sr=SR,n_fft=N_FFT,hop_length=HOP,n_mfcc=N_MFCC,center=True,pad_mode="constant").T
