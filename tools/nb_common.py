"""Cells shared by the notebooks."""

SETUP_CELL = '''import os, sys
from google.colab import drive
drive.mount('/content/drive')
# Code and outputs live in one folder on Drive; raw data are kept on the session disk (/content/data).
PROJECT = next((p for p in ('/content/drive/MyDrive/YZProje', '/content/drive/MyDrive/YZProje/YZProje')
                if os.path.isfile(p + '/src/config.py')), None)
assert PROJECT, "YZProje/src/config.py not found on Drive: put the project folder at MyDrive/YZProje."
os.chdir(PROJECT); sys.path.insert(0, PROJECT)
os.environ['KNEE_OUTPUT_DIR'] = PROJECT + '/outputs'
os.environ['KNEE_DATA_ROOT'] = '/content/data'
print('Project folder:', PROJECT)'''

DATA_CELL = '''# If the images are not on the session disk: first the archive copy on Drive, otherwise download it and save the archive to Drive.
from src import config as C, data_prep
print('Data ready:', data_prep.ensure_data())'''
