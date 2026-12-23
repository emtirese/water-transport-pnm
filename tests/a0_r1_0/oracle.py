"""Independent scalar targets. Import only the standard library."""
from decimal import Decimal as D, localcontext
from math import cos, radians

MW = D("0.01801528")
RHO = D("997")
PL = D("1e-15")
T = D("350.15")
P = D("110000")
RG = D("8.31446261815324")
DIFF = D("2.5e-5")
G = D("1e-9")
XS = D("-.20")
XC = D("-.22")
Q = G*(XS-XC)


def volume(rate, seconds=1):
    return D(str(rate))*MW/RHO*D(str(seconds))


def time(pl, q):
    return D(str(pl))*PL/abs(volume(q))


def saturation():
    # Poling Antoine constants for water, with kelvin and pascal.
    with localcontext() as ctx:
        ctx.prec = 45
        return D(10)**(D("10.11564")-D("1687.537")/(T-D("42.98")))


def potential(rh):
    with localcontext() as ctx:
        ctx.prec = 45
        return (1-D(str(rh))*saturation()/P).ln()


def series(x0,x2,g0,g1):
    x0,x2,g0,g1 = (D(str(v)) for v in (x0,x2,g0,g1))
    x1 = (g0*x0+g1*x2)/(g0+g1)
    return x1,g0*(x1-x0)


def geometry():
    d0,dt,d1,spacing = map(D,("40e-6","20e-6","60e-6","100e-6"))
    a = (d0*d0-dt*dt).sqrt()/2
    c = (d1*d1-dt*dt).sqrt()/2
    lengths = (a,spacing-a-c,c)
    cd = P/(RG*T)*DIFF
    gs = tuple(cd*dia**2/le for dia,le in zip((d0,dt,d1),lengths))
    return lengths,gs,1/sum(1/g for g in gs)


def entry(diameter_um,theta=98):
    return -4*.072*cos(radians(theta))/(diameter_um*1e-6)


def component_sets(nodes, edges):
    """Reachability by set closure, independent of production graph labeling."""
    groups = []
    todo = set(nodes)
    while todo:
        part = {min(todo)}
        while True:
            expanded = part | {v for a,b in edges for u,v in ((a,b),(b,a)) if u in part}
            if expanded==part:
                break
            part = expanded
        groups.append(sorted(part))
        todo -= part
    return groups


def targets():
    u = volume(Q)/PL
    xr,qr = series("-.22","-.20","1e-9","2e-9")
    lengths,gs,geq = geometry()
    return {
        "V01":{"free_x":xr,"through_q":qr,"conduit_lengths_m":lengths,"segments":gs,"geometry_g":geq},
        "V02":{"q":Q,"delta_mass_kg":Q*MW,"delta_volume_m3":volume(Q),"final_pL":D(".5")+u},
        "V03":{"q":-Q,"delta_mass_kg":-Q*MW,"delta_volume_m3":-volume(Q),"final_pL":D(".5")-u,
               "depletion_s":time(".5",Q)},
        "V04":{"q":0,"final_pL":D(".5"),"finite_event":False},
        "V05":{"saturation_pa":saturation(),"x_equilibrium":potential(1),
               "dry_potentials":{h:potential(h) for h in (".99","1","1.01")},
               "nucleation_q":G*(potential(1)-potential("1.01"))},
        "V06":{"pressure_pa":[entry(d) for d in (20,10,5)],"first":1},
        "V07":{"throat_s":time(".2",Q),"pore_s":time(".8",Q),"total_s":time(1,Q),
               "fixed_rate_history":[{"s":t,"throat_pL":min(D(".2"),u*D(str(t))),
                 "target_pL":max(D(0),u*D(str(t))-D(".2"))} for t in (0,.5,1,2)]},
        "V08":{"opposing_q":D("-5e-12"),"net_q":D("15e-12"),"post_fill_q":D("10e-12"),
               "single_throat_s":time(".1",Q),"opposing_throat_s":time(".1","15e-12")},
        "V09":{"threshold_pa":entry(20,120),"depletion_s":time(".5",Q)},
        "V10":{"dt_s":.5,"growth_pL":.125,"withdrawal_pL":-.05,"retreat_pL":.35,"net_pL":.075},
        "V11":{"before":[[1,2]],"bridge":[[1],[2]],"loop":[[1,2,3],[5]],"merge":[[1,2]]},
        "V12":{"full_q_mol_s":D("-1.25e-10"),
               "partial_q_mol_s":D("1.25e-10")+series("-.25","-.125","2e-9","1e-9")[1]},
    }


def default_json(value):
    if isinstance(value,D):
        return str(value)
    raise TypeError(type(value).__name__)
