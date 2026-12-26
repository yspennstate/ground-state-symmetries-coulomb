"""Independent numerical controls. Run with assertions enabled."""
from collections import Counter
from pathlib import Path
from itertools import product
from math import isqrt, pi, cos, fsum, isclose, sqrt
from csv import DictReader

folder = Path(__file__).resolve().parents[1] / "data"
def table(name):
    with (folder / (name + ".csv")).open() as f:
        return list(DictReader(f))

limit = 1100
side = isqrt(limit)
counts = Counter(x*x+y*y+z*z for x,y,z in product(range(-side,side+1), repeat=3))
shells = sorted(m for m in counts if 0 < m <= limit)
rows = table("counts")
assert shells == [int(r["m"]) for r in rows]
before = counts[0]
condition = {}
for m,row in zip(shells,rows):
    after = before + counts[m]
    assert (before,after) == (int(row["L"]),int(row["U"]))
    volume = 4*pi*m*sqrt(m)/3
    assert isclose(volume,float(row["volume"]),rel_tol=1e-14)
    status = "undecided"
    if 9*106**2*after**2 < 16*333**2*m**3:
        assert after < volume
        status = "broken"
    if 9*113**2*before**2 > 16*355**2*m**3:
        assert before > volume
        status = "uniform"
    assert row["condition"] == status
    condition[m] = status
    before = after
assert Counter(condition.values()) == dict(broken=189, uniform=152, undecided=578)
for lo,hi,tag in [(480,485,"broken"),(990,996,"uniform")]:
    assert [condition[k] for k in shells if lo <= k <= hi] == [tag]*6
assert 991 not in shells
print(len(shells),Counter(condition.values()))

# Evaluate the original two-orbital energy before eliminating the mean exponent.
for row in table("atomic_branches"):
    Z = float(row["charge"])
    for z,col in [(0,"equal_energy"),(float(row["contrast_squared"]),"unequal_energy")]:
        u = (Z-(1-z)*(5-z)/16)/(1+z)
        a,b = u*(1+sqrt(z)),u*(1-sqrt(z))
        E = (a*a+b*b)/2-Z*(a+b)+a*b*(a*a+3*a*b+b*b)/(a+b)**3
        assert abs(E-float(row[col])) < 1e-13
        if z:
            assert abs(17-16*Z+2*z-3*z*z) < 1e-13
# Midpoint quadrature at full amplitude on a different mesh.
last = table("cosine_ratios")[-1]
assert float(last["A"]) == 1
for N in (2,3,5):
    n = 3001
    B = fsum((N+cos(2*pi*(k+.5)/n))**(4/3)-N**(4/3) for k in range(n))/n
    ratio = (1/8)/B/(9*N**(2/3)/8)
    assert abs(ratio-float(last["ratio"+str(N)])) < 1e-12
    print(N,ratio)
