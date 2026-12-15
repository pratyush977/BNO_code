"""Reduced risk objective and surrogate-based design derivatives.

Reuses the common risk formulation and streams sample-wise gradients
and Hessian actions to limit memory usage.
"""
import numpy as np
from reduced_risk import ReducedRisk


class SurrogateRisk(ReducedRisk):
    def gradient(self, y):
        self.evaluate(y)
        if not self.has_grad:
            self.gz = 2*self.args.beta*self.Kz.copy()
            self.grad_g = np.zeros_like(self.z)
            for i, sample in enumerate(self.samples):
                G = self.p.derivatives(self.z, sample)
                GQ, Gg = G[0], self.s1[i]*G[1]
                self.gz += self.wQ[i]*GQ + self.p1*self.wg[i]*Gg
                self.grad_g += self.wg[i]*Gg
            self.has_grad = True
        return self.d*self.gz

    def hessian(self, y, v):
        self.gradient(y)
        dz = self.d*v
        hz = (2*self.args.beta*self.matvec(self.K,dz)
              + self.p2*np.dot(self.grad_g,dz)*self.grad_g)
        sums = np.zeros((2,len(dz)))
        direction_sums = np.zeros(2)
        for i, sample in enumerate(self.samples):
            G, H = self.p.derivatives(self.z, sample, dz)
            GQ, GI = G
            HQ, HI = H
            Gg = self.s1[i]*GI
            Hg = self.s1[i]*HI + self.s2[i]*np.dot(GI,dz)*GI
            hz += self.wQ[i]*HQ + self.p1*self.wg[i]*Hg
            for j,(k,grad,weight) in enumerate(((self.kQ[i],GQ,1.),(self.kg[i],Gg,self.p1))):
                d = np.dot(grad,dz)
                hz += weight*k*d*grad
                sums[j] += k*grad
                direction_sums[j] += k*d
        for j,(total,weight) in enumerate(((self.kQ.sum(),1.),(self.kg.sum(),self.p1))):
            if total > np.finfo(float).tiny:
                hz -= weight*(direction_sums[j]/total)*sums[j]
        return self.d*hz + self.dd*v*self.gz
