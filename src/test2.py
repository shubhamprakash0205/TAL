import torch.nn as nn
import torch 


"""
x = torch.randn(5,1)
print(x,x.shape,x.ndim)

y = torch.randint(size=(5,),high = 10,low =3)
print(y,y.ndim)
"""

positions = torch.arange(101)
x = positions.unsqueeze(dim =-1)
#y = positions.unsqueeze(dim = 0)
y = torch.tensor([1,0,-1])
print(positions.shape,x.shape,y.shape)
print(positions.ndim,x.ndim,y.ndim)
z = x+y
print(z,z.shape)
print()
print(z[0])
print(z[-1])
print()
z[-5] = torch.tensor([5,6,7])
#z[-1] = None
print(z) 

print('__'*10)
print()
a = torch.randint(size=(25,9),low = 0 , high= 15)
b = torch.arange(101)
b = b[:,None]
c = torch.tensor([-1,0,1])[None,:]
print(b,b.shape,b.ndim)
print()
print(c,c.shape,c.ndim)
d = b+c
#d[0] = torch.tensor([1,1,2])
print()
print(a,a.shape,a.ndim)
print()
print(d,d.shape,d.ndim)
print()
#e = a[d]
#print(e,e.shape,e.ndim)












