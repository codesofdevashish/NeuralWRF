"""Physical constants (SI). Values follow WRF-ARW conventions where one exists."""

G = 9.81          # gravitational acceleration [m s-2]
RD = 287.0        # gas constant, dry air [J kg-1 K-1]
CP = 1004.5       # heat capacity of dry air at constant pressure (3.5 RD) [J kg-1 K-1]
CV = CP - RD      # heat capacity of dry air at constant volume [J kg-1 K-1]
GAMMA = CP / CV   # ratio of heat capacities [1]
KAPPA = RD / CP   # [1]
P0 = 1.0e5        # reference pressure [Pa]
RV = 461.6        # gas constant, water vapour [J kg-1 K-1]
RV_RD = RV / RD   # [1]; theta_m = theta * (1 + RV_RD * qv)
LV = 2.5e6        # latent heat of vaporisation [J kg-1]
THETA_REF = 300.0 # constant subtracted before advecting theta_m, for float32 accuracy [K]
