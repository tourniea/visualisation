# -*- coding: utf-8 -*-
"""
Created on Fri Oct 24 10:24:23 2025

@author: laura
"""

import numpy as np
import scipy.special as sc
from numpy import meshgrid


class Systeme:
    def __init__(self,dM=2, theta=0.25, u=10, alpha_L=10, alpha_T=7.5):
        self.dM=dM
    
        self.theta=theta
 
        self.u=u
 
        self.alpha_L=alpha_L

        self.alpha_T=alpha_T
        
    def __repr__(self):
        return 'Systeme {\n    dM =' + str(self.dM) +    '\n    theta =' + str(self.theta) +    '\n    u =' + str(self.u) +    '\n    alpha_L =' + str(self.alpha_L) + '\n    alpha_T =' + str(self.alpha_T) +   '\n}'  
        
    @property
    def d11(self):
        return self.u*self.alpha_L
        
    @property
    def d22(self):
        return self.u*self.alpha_T
        
    @property
    def d33(self):
        return self.u*self.alpha_T
        
    @property
    def dtilde(self):
        return np.sqrt(self.d22*self.d33)
        
    
    def rtilde(self, x, y, z):
        return np.sqrt((self.d22*self.d33*np.power(x,2))+(self.d11*self.d33*np.power(y,2))+(self.d11*self.d22*np.power(z,2)))/self.dtilde
        
    @property
    def dM(self):
        return  self.__dM
        
    @dM.setter
    def dM(self, dM):
        if dM < 0:
            raise Exception('dM doit être positive')
        self.__dM=dM
            
    @property
    def theta(self):
        return  self.__theta  
        
    @theta.setter
    def theta(self, theta):
        if theta < 0 or theta > 1:
            raise Exception('theta doit être compris entre 0 et 1')
        self.__theta=theta
            
    @property
    def u(self):
        return  self.__u
        
    @u.setter
    def u(self, u):
        if u < 0:
            raise Exception('u doit être positive')
        self.__u=u
    
    @property
    def alpha_L(self):
        return  self.__alpha_L
        
    @alpha_L.setter
    def alpha_L(self, alpha_L):
        if alpha_L < 0:
            raise Exception('alpha_L doit être positive')
        self.__alpha_L=alpha_L
    
    @property
    def alpha_T(self):
        return  self.__alpha_T
        
    @alpha_T.setter
    def alpha_T(self, alpha_T):
        if alpha_T < 0:
            raise Exception('alpha_T doit être positive')
        self.__alpha_T=alpha_T
    

    def terme1(self,x,y,z):
        return self.dM/(self.theta*8*np.pi*self.dtilde*self.rtilde(x,y,z))
    
    def terme2(self,x):
        return np.exp(self.u*x/(2*self.d11))
    
    def terme3(self,x,y,z):
        return np.exp(self.u*self.rtilde(x,y,z)/(2*self.d11))
        #return self.u
    
    def terme4(self,x,y,z,t):
        return sc.erfc((self.rtilde(x,y,z)+self.u*t)/(2*np.sqrt(self.d11*t)))
        
    def terme5(self,x,y,z):
        return np.exp(-self.u*self.rtilde(x,y,z)/(2*self.d11))
    
    def terme6(self,x,y,z,t):
        return sc.erfc((self.rtilde(x,y,z)-self.u*t)/(2*np.sqrt(self.d11*t)))
    
    def concentration(self,x,y,z,t):
        return self.terme1(x,y,z)*self.terme2(x)*(self.terme3(x,y,z)*self.terme4(x,y,z,t)+ self.terme5(x,y,z)*self.terme6(x,y,z,t))
    
    @staticmethod
    def linspace(mini, maxi, nbPts=200):
        t=np.linspace(mini, maxi, nbPts)
        t[t==0]=1e-16
        return t
    
    def CDiscrete(self,x,y,z,tmax,nbPts=200):
        t=Systeme.linspace(0,tmax,nbPts)
        X,T=np.meshgrid(x,t)
        Y,_=np.meshgrid(y,t)
        Z,_=np.meshgrid(z,t)
        c=self.concentration(X, Y, Z, T)
        return ((c,t))


# importations diverses
if __name__ == "__main__":
    """
    c=Systeme()
    print(Systeme.linspace(0,1,10))
    print(np.linspace(0,1,10))
    #c.concentration(1,1,0,1)
    """
    from matplotlib.pyplot import plot # fonction de traçage de courbes
    # trois points : (10,0,0), (20,0,0), (50,0,0)
    x=[10, 20, 50] 
    z=y=[0]*3
    
    s=Systeme() # création d'une instance de Systeme avec les paramètres par défaut
    C,t=s.CDiscrete(x,y,z,1000) # t reçoit l'échantillonnage calculé du temps et 
                                # C les valeurs de la concentration pour chaque point 
                                # et chaque temps. Les points varient horizontalement 
                                # et le temps, verticalement.
    plot(t,C*1e4) # affichage des trois courbes.
    
                