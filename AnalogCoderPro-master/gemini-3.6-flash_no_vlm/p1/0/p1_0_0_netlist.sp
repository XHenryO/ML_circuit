
Vdd Vdd 0 5.0

Vin Vin 0 1.0

M1 Vout Vin 0 0 nmos_model l=1e-06 w=5e-05

R1 Vout Vdd 1kOhm

.model nmos_model nmos (kp=0.0001 level=1 vto=0.5)


