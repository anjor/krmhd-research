import numpy as np
from scipy.optimize import curve_fit
y=np.array([13.152,16.443,18.420,24.623]); s=np.array([0.276,0.604,0.643,0.616])
kd=np.array([0.4969*21,0.5406*31,0.5749*42,0.6513*85])
P=(kd/kd[0])**(2/3)
f=lambda P,A,x0: A/(1+np.sqrt(1+(1/(x0*P))**2))
p,c=curve_fit(f,P,y,p0=[60,0.28],sigma=s,absolute_sigma=True)
chi2=(((f(P,*p)-y)/s)**2).sum()
P512=((kd[-1]*kd[-1]/kd[-2])/kd[0])**(2/3)
J=np.array([(f(P512,p[0]+1e-6,p[1])-f(P512,*p))/1e-6,(f(P512,p[0],p[1]+1e-6)-f(P512,*p))/1e-6])
print('A,x0',p,'chi2',chi2,'fit',f(P,*p),'T512',f(P512,*p),'+-',np.sqrt(J@c@J),'Tinf',p[0]/2)
