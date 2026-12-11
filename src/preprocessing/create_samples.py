"""
Randomly select records and Generate the 1M-75M CSV files

categorical encoding since some variables such as age are represented
as strings that contain an age range, which will need to be encoded
into integers; further considerations include checking data quality,
possible class imbalance, and the relationship between prediction time
and information available to the model.

Keep count of all 21 variables and represent them graphically using
MatPlotLib

"""

import pandas as pd
import numpy as np
import matplotlib as plt