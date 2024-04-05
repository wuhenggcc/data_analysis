import numpy as np
from scipy.optimize import curve_fit

class IVTfit:
    def __init__(self) -> None:
        self._Hc1 = np.nan
        self._lambda0 = np.nan
        self._Tc = np.nan
        self._Ic = np.nan
        self._b = np.nan ## width of the sample
        self._c = np.nan ## thickness of the sample
        self._a = np.nan ## length of the smaple, which is normally useless
        self._Jc = np.nan
        self.mu0 = 1.25663706143e-6 ## unit H/m or N/m^2; vacuum permeability

    @property
    def Hc1(self):
        return self._Hc1
    
    @property
    def lambda0(self):
        return self._lambda0

    @property
    def Ic(self):
        return self._Ic
    
    @property
    def Tc(self):
        return self._Tc
    
    @property
    def b(self):
        return self._b

    @property
    def c(self):
        return self._c

    @property
    def Jc(self):
        return self._Jc

    def lambdaT(self, t):
        """
        calculate lambda at a specific temperature
        formular from book of Tinkham 
        """
        if t>self.Tc:
            raise ValueError(r"lambda T can only exist when T is lower than Tc!")
        else:
            return self.lambda0/np.sqrt(2*(1-t/self.Tc))
    
    @Ic.setter
    def Ic(self, t):
        """
        calculate Ic at a specific temperature
        """
        if t>self.Tc:
            raise ValueError(r"lambda T can only exist when T is lower than Tc!")
        else:
            return self.Hc1/self.lambdaT(t)

    def Ic(self, lambda0):
        """
        calculate Ic from lambda0 and b
        """
        pass