#!/usr/bin/python
# -*- coding: UTF-8 -*-

from logicqubit.logic import *

logicQuBit = LogicQuBit(2, symbolic=False)

a = Qubit()
b = Qubit()

a.H()
a.printLastOperator()
b.CNOT(a)

#logicQuBit.H(a)
#logicQuBit.CNOT(a,b)

print(a.getName())
print(b.getName())

logicQuBit.setAllQubitSymbolValues(1,0)

print(logicQuBit.densityMatrix())
print(logicQuBit.getPurity())

logicQuBit.plotDensityMatrix()

logicQuBit.measure([a, b])
logicQuBit.printOperations()
logicQuBit.plot()
